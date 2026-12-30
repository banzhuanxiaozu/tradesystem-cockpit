"""
Portfolio-level simulator for "pool rotation" strategies.

Why this exists
- The original pool simulator (`optimize_rotation_score.simulate_periodic_pool_mtm`) tracks each slot as an
  independent book and lets weights drift (no cross-slot rebalancing).
- For production / monitoring we want a more realistic portfolio view:
  - monthly equal-weight rebalance across slots (sell winners / buy losers)
  - allow "catch-up" entry when an index becomes selected while its signal is already in-position
  - cash accrues at a configurable annual rate

This module is intentionally UI-agnostic and can be reused by training scripts.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def rf_factor(annual_rate: float, days: int) -> float:
    r = float(annual_rate)
    if (not np.isfinite(r)) or r <= 0 or days <= 0:
        return 1.0
    return float((1.0 + r) ** (float(days) / 365.25))


def split_codes(s: object) -> List[str]:
    codes = [c.strip() for c in str(s or "").split(",") if str(c).strip()]
    return [str(c) for c in codes]


def build_targets_by_date(
    *,
    trading_dates: List[pd.Timestamp],
    selection_df: pd.DataFrame,
    pool_size: int,
) -> Dict[pd.Timestamp, List[str]]:
    """
    From `simulate_periodic_pool_mtm` selection_df build {date -> slot_codes}.
    Priority: core+satellite, fallback: selected.
    """
    if selection_df is None or selection_df.empty:
        raise ValueError("selection_df 为空")
    if "date" not in selection_df.columns:
        raise ValueError("selection_df 缺少 date 列")

    sel = selection_df.copy()
    sel["date"] = pd.to_datetime(sel["date"])
    sel = sel.sort_values("date")

    slot_by_date: Dict[pd.Timestamp, List[str]] = {}
    for _, r in sel.iterrows():
        d = pd.to_datetime(r["date"])
        core = split_codes(r.get("core", ""))
        sat = split_codes(r.get("satellite", ""))
        slot_codes = [*core, *sat]
        if len(slot_codes) != int(pool_size):
            selected = split_codes(r.get("selected", ""))
            slot_codes = selected[: int(pool_size)]
            if len(slot_codes) < int(pool_size):
                slot_codes = slot_codes + [""] * int(int(pool_size) - len(slot_codes))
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


def monthly_first_trading_dates(trading_dates: List[pd.Timestamp]) -> List[pd.Timestamp]:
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
        return bool(self.holding_code and np.isfinite(float(self.shares)) and float(self.shares) > 0)


def slot_value(slot: SlotState, *, t_idx: int, close_matrix: Dict[str, np.ndarray]) -> float:
    v = float(slot.cash) if np.isfinite(float(slot.cash)) else 0.0
    if slot.is_open:
        px = float(close_matrix[str(slot.holding_code)][int(t_idx)])
        if np.isfinite(px) and px > 0:
            v += float(slot.shares) * float(px)
    return float(v)


def _build_trade_intervals(
    *,
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
    force_close_end_keys: Optional[set[Tuple[str, int]]] = None,
) -> Tuple[Dict[str, List[Tuple[int, Optional[int]]]], Dict[str, List[int]]]:
    """
    Convert (code,buy_idx)->(sell_idx, factor) mapping into per-code sorted intervals.
    - sell_idx=None means "keep open" (used for live-style ignore forced end close).
    """
    force_close_end_keys = set(force_close_end_keys or set())
    intervals_by_code: Dict[str, List[Tuple[int, Optional[int]]]] = {}
    for (code, buy_idx), (sell_idx, _factor) in trade_lookup_idx.items():
        c = str(code)
        bi = int(buy_idx)
        si: Optional[int] = None if (c, bi) in force_close_end_keys else int(sell_idx)
        intervals_by_code.setdefault(c, []).append((bi, si))
    buy_idx_list_by_code: Dict[str, List[int]] = {}
    for c, lst in intervals_by_code.items():
        lst.sort(key=lambda x: x[0])
        buy_idx_list_by_code[c] = [int(bi) for bi, _si in lst]
    return intervals_by_code, buy_idx_list_by_code


def active_trade_at(
    *,
    intervals_by_code: Dict[str, List[Tuple[int, Optional[int]]]],
    buy_idx_list_by_code: Dict[str, List[int]],
    code: str,
    t_idx: int,
) -> Optional[Tuple[int, Optional[int]]]:
    """
    Return (signal_buy_idx, signal_sell_idx) if a signal is active at t_idx, else None.
    Active iff buy_idx <= t_idx < sell_idx (sell_idx=None means always active).
    """
    c = str(code)
    lst = intervals_by_code.get(c)
    if not lst:
        return None
    buys = buy_idx_list_by_code.get(c) or []
    j = int(bisect_right(buys, int(t_idx)) - 1)
    if j < 0:
        return None
    bi, si = lst[j]
    if si is None:
        return (int(bi), None)
    if int(t_idx) < int(si):
        return (int(bi), int(si))
    return None


def simulate_eqw_rebalance_equity(
    *,
    trading_dates: List[pd.Timestamp],
    targets_by_date: Dict[pd.Timestamp, List[str]],
    close_matrix: Dict[str, np.ndarray],
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
    date_to_idx: Dict[pd.Timestamp, int],
    pool_size: int,
    core_slots: int,
    cash_annual_rate: float,
    single_side_fee: float,
    rebalance_dates: Optional[List[pd.Timestamp]] = None,
    force_close_end_keys: Optional[set[Tuple[str, int]]] = None,
    catchup_entry: bool = True,
) -> Tuple[pd.Series, int, pd.Series, Dict[str, float]]:
    """
    Portfolio simulation with:
    - per-slot cash + shares bookkeeping
    - equal-weight rebalance on `rebalance_dates` (default: first trading day each month)
    - entry on signal day, optionally "catch-up" entry if selected while signal already active

    Returns:
    - equity_series (index=trading_dates)
    - executed_trades (count of entries, including catch-up if enabled)
    - trades_by_year (buy-year count series)
    - stats dict
    """
    fee = float(np.clip(float(single_side_fee), 0.0, 0.5))
    cash_rate = float(cash_annual_rate) if np.isfinite(float(cash_annual_rate)) else 0.0
    force_close_end_keys = set(force_close_end_keys or set())

    intervals_by_code, buy_idx_list_by_code = _build_trade_intervals(
        trade_lookup_idx=trade_lookup_idx,
        force_close_end_keys=force_close_end_keys,
    )

    slots: List[SlotState] = [SlotState(cash=1.0 / float(pool_size)) for _ in range(int(pool_size))]
    reb_set = set(pd.to_datetime(rebalance_dates)) if rebalance_dates is not None else set(monthly_first_trading_dates(trading_dates))

    equity_vals: List[float] = []
    buy_dates: List[pd.Timestamp] = []

    signal_entries = 0
    catchup_entries = 0
    closes = 0
    rebalance_events = 0
    rebalance_sell_notional = 0.0
    rebalance_buy_cash = 0.0

    dates = pd.to_datetime(trading_dates)
    prev_date: Optional[pd.Timestamp] = None

    for d in dates:
        t_idx = int(date_to_idx[pd.to_datetime(d)])

        # cash interest on each slot cash (自然日)
        if prev_date is not None and cash_rate > 0:
            gap = int((pd.to_datetime(d) - pd.to_datetime(prev_date)).days)
            if gap > 0:
                rf = rf_factor(cash_rate, gap)
                for s in slots:
                    s.cash = float(s.cash) * float(rf)

        # update targets
        targets = targets_by_date.get(pd.to_datetime(d), [""] * int(pool_size))
        for i in range(int(pool_size)):
            slots[i].target_code = str(targets[i] if i < len(targets) else "").strip()

        # close on sell_idx
        for s in slots:
            if (not s.is_open) or (s.sell_idx is None) or int(s.sell_idx) != int(t_idx):
                continue
            code = str(s.holding_code)
            px = float(close_matrix[code][t_idx])
            if np.isfinite(px) and px > 0 and np.isfinite(float(s.shares)) and float(s.shares) > 0:
                s.cash += float(s.shares) * float(px) * float(1.0 - fee)
            s.shares = 0.0
            s.holding_code = ""
            s.sell_idx = None
            s.buy_idx = None
            closes += 1

        # open signals / catch-up for flat slots
        for s in slots:
            if s.is_open:
                continue
            code = str(s.target_code)
            if not code:
                continue
            active = active_trade_at(
                intervals_by_code=intervals_by_code,
                buy_idx_list_by_code=buy_idx_list_by_code,
                code=str(code),
                t_idx=int(t_idx),
            )
            if active is None:
                continue
            signal_buy_idx, sell_idx_use = active
            if (not bool(catchup_entry)) and int(signal_buy_idx) != int(t_idx):
                continue

            px0 = float(close_matrix[str(code)][t_idx])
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
            s.holding_code = str(code)
            s.sell_idx = int(sell_idx_use) if sell_idx_use is not None else None
            s.buy_idx = int(t_idx)
            buy_dates.append(pd.to_datetime(d))
            if int(signal_buy_idx) == int(t_idx):
                signal_entries += 1
            else:
                catchup_entries += 1

        # equal-weight rebalance across slots (at close of rebalance day)
        if pd.to_datetime(d) in reb_set:
            values_pre = [slot_value(s, t_idx=t_idx, close_matrix=close_matrix) for s in slots]
            equity_pre = float(sum(values_pre))
            if np.isfinite(equity_pre) and equity_pre > 0:
                target = float(equity_pre) / float(pool_size)

                cash_pool = 0.0
                sold_notional = 0.0
                buy_cash = 0.0

                # pull excess
                for s, v in zip(slots, values_pre):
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
                        cash_pool += float(sell_val) * float(1.0 - fee)
                        sold_notional += float(sell_val)
                    else:
                        move = float(min(float(excess), float(s.cash)))
                        if move <= 1e-12:
                            continue
                        s.cash = float(s.cash) - float(move)
                        cash_pool += float(move)

                # fill deficits (stable order)
                values_mid = [slot_value(s, t_idx=t_idx, close_matrix=close_matrix) for s in slots]
                deficits: List[Tuple[SlotState, float]] = []
                for s, v in zip(slots, values_mid):
                    need = float(target) - float(v)
                    if need > 1e-12:
                        deficits.append((s, float(need)))
                for s, need in deficits:
                    if cash_pool <= 1e-12:
                        break
                    spend = float(min(float(need), float(cash_pool)))
                    if spend <= 1e-12:
                        continue
                    if not s.is_open:
                        s.cash = float(s.cash) + float(spend)
                        cash_pool -= float(spend)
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

                if cash_pool > 1e-12:
                    slots[0].cash = float(slots[0].cash) + float(cash_pool)
                    cash_pool = 0.0

                rebalance_events += 1
                rebalance_sell_notional += float(sold_notional)
                rebalance_buy_cash += float(buy_cash)

        equity = float(sum(slot_value(s, t_idx=t_idx, close_matrix=close_matrix) for s in slots))
        equity_vals.append(equity)
        prev_date = pd.to_datetime(d)

    equity_s = pd.Series(equity_vals, index=dates, name="equity").astype(float)
    buy_year = pd.Series(pd.to_datetime(buy_dates)).dt.year if buy_dates else pd.Series(dtype=int)
    trades_by_year = buy_year.value_counts().sort_index()

    stats = {
        "signal_entries": float(signal_entries),
        "catchup_entries": float(catchup_entries),
        "closes": float(closes),
        "rebalance_events": float(rebalance_events),
        "rebalance_sell_notional": float(rebalance_sell_notional),
        "rebalance_buy_cash": float(rebalance_buy_cash),
    }
    executed = int(len(buy_dates))
    return equity_s, executed, trades_by_year, stats


def simulate_eqw_rebalance_equity_with_forced_liquidation(
    *,
    trading_dates: List[pd.Timestamp],
    targets_by_date: Dict[pd.Timestamp, List[str]],
    close_matrix: Dict[str, np.ndarray],
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
    date_to_idx: Dict[pd.Timestamp, int],
    pool_size: int,
    core_slots: int,
    cash_annual_rate: float,
    single_side_fee: float,
    rebalance_dates: Optional[List[pd.Timestamp]] = None,
    force_close_end_keys: Optional[set[Tuple[str, int]]] = None,
    catchup_entry: bool = True,
    force_liquidate_dates: Optional[set[pd.Timestamp]] = None,
) -> Tuple[pd.Series, int, pd.Series, Dict[str, float]]:
    """
    在 simulate_eqw_rebalance_equity 的基础上，支持在指定日期“强制平仓”（按当日收盘价 + 单边手续费）。

    典型用途：策略层周度切换（每周首日收盘强平旧策略仓位，再按新策略 targets 重新开仓）。
    """
    fee = float(np.clip(float(single_side_fee), 0.0, 0.5))
    cash_rate = float(cash_annual_rate) if np.isfinite(float(cash_annual_rate)) else 0.0
    force_close_end_keys = set(force_close_end_keys or set())
    force_liquidate_dates = set(pd.to_datetime(list(force_liquidate_dates or set())))

    intervals_by_code, buy_idx_list_by_code = _build_trade_intervals(
        trade_lookup_idx=trade_lookup_idx,
        force_close_end_keys=force_close_end_keys,
    )

    slots: List[SlotState] = [SlotState(cash=1.0 / float(pool_size)) for _ in range(int(pool_size))]
    reb_set = set(pd.to_datetime(rebalance_dates)) if rebalance_dates is not None else set(monthly_first_trading_dates(trading_dates))

    equity_vals: List[float] = []
    buy_dates: List[pd.Timestamp] = []

    signal_entries = 0
    catchup_entries = 0
    closes = 0
    rebalance_events = 0
    rebalance_sell_notional = 0.0
    rebalance_buy_cash = 0.0

    forced_liq_events = 0
    forced_liq_positions = 0
    forced_liq_notional = 0.0

    dates = pd.to_datetime(trading_dates)
    prev_date: Optional[pd.Timestamp] = None

    for d in dates:
        t_idx = int(date_to_idx[pd.to_datetime(d)])

        # cash interest on each slot cash (自然日)
        if prev_date is not None and cash_rate > 0:
            gap = int((pd.to_datetime(d) - pd.to_datetime(prev_date)).days)
            if gap > 0:
                rf = rf_factor(cash_rate, gap)
                for s in slots:
                    s.cash = float(s.cash) * float(rf)

        # update targets
        targets = targets_by_date.get(pd.to_datetime(d), [""] * int(pool_size))
        for i in range(int(pool_size)):
            slots[i].target_code = str(targets[i] if i < len(targets) else "").strip()

        # forced liquidation (at close of this day)
        if pd.to_datetime(d) in force_liquidate_dates:
            forced_liq_events += 1
            for s in slots:
                if not s.is_open:
                    continue
                code = str(s.holding_code)
                px = float(close_matrix[code][t_idx])
                if np.isfinite(px) and px > 0 and np.isfinite(float(s.shares)) and float(s.shares) > 0:
                    notional = float(s.shares) * float(px)
                    s.cash += float(notional) * float(1.0 - fee)
                    forced_liq_notional += float(notional)
                s.shares = 0.0
                s.holding_code = ""
                s.sell_idx = None
                s.buy_idx = None
                forced_liq_positions += 1

        # close on sell_idx
        for s in slots:
            if (not s.is_open) or (s.sell_idx is None) or int(s.sell_idx) != int(t_idx):
                continue
            code = str(s.holding_code)
            px = float(close_matrix[code][t_idx])
            if np.isfinite(px) and px > 0 and np.isfinite(float(s.shares)) and float(s.shares) > 0:
                s.cash += float(s.shares) * float(px) * float(1.0 - fee)
            s.shares = 0.0
            s.holding_code = ""
            s.sell_idx = None
            s.buy_idx = None
            closes += 1

        # open signals / catch-up for flat slots
        for s in slots:
            if s.is_open:
                continue
            code = str(s.target_code)
            if not code:
                continue
            active = active_trade_at(
                intervals_by_code=intervals_by_code,
                buy_idx_list_by_code=buy_idx_list_by_code,
                code=str(code),
                t_idx=int(t_idx),
            )
            if active is None:
                continue
            signal_buy_idx, sell_idx_use = active
            if (not bool(catchup_entry)) and int(signal_buy_idx) != int(t_idx):
                continue

            px0 = float(close_matrix[str(code)][t_idx])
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
            s.holding_code = str(code)
            s.sell_idx = int(sell_idx_use) if sell_idx_use is not None else None
            s.buy_idx = int(t_idx)
            buy_dates.append(pd.to_datetime(d))
            if int(signal_buy_idx) == int(t_idx):
                signal_entries += 1
            else:
                catchup_entries += 1

        # equal-weight rebalance across slots (at close of rebalance day)
        if pd.to_datetime(d) in reb_set:
            values_pre = [slot_value(s, t_idx=t_idx, close_matrix=close_matrix) for s in slots]
            equity_pre = float(sum(values_pre))
            if np.isfinite(equity_pre) and equity_pre > 0:
                target = float(equity_pre) / float(pool_size)

                cash_pool = 0.0
                sold_notional = 0.0
                buy_cash = 0.0

                # pull excess
                for s, v in zip(slots, values_pre):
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
                        cash_pool += float(sell_val) * float(1.0 - fee)
                        sold_notional += float(sell_val)
                    else:
                        move = float(min(float(excess), float(s.cash)))
                        if move <= 1e-12:
                            continue
                        s.cash = float(s.cash) - float(move)
                        cash_pool += float(move)

                # fill deficits (stable order)
                values_mid = [slot_value(s, t_idx=t_idx, close_matrix=close_matrix) for s in slots]
                deficits: List[Tuple[SlotState, float]] = []
                for s, v in zip(slots, values_mid):
                    need = float(target) - float(v)
                    if need > 1e-12:
                        deficits.append((s, float(need)))
                for s, need in deficits:
                    if cash_pool <= 1e-12:
                        break
                    spend = float(min(float(need), float(cash_pool)))
                    if spend <= 1e-12:
                        continue
                    if not s.is_open:
                        s.cash = float(s.cash) + float(spend)
                        cash_pool -= float(spend)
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

                if cash_pool > 1e-12:
                    slots[0].cash = float(slots[0].cash) + float(cash_pool)
                    cash_pool = 0.0

                rebalance_events += 1
                rebalance_sell_notional += float(sold_notional)
                rebalance_buy_cash += float(buy_cash)

        equity = float(sum(slot_value(s, t_idx=t_idx, close_matrix=close_matrix) for s in slots))
        equity_vals.append(equity)
        prev_date = pd.to_datetime(d)

    equity_s = pd.Series(equity_vals, index=dates, name="equity").astype(float)
    buy_year = pd.Series(pd.to_datetime(buy_dates)).dt.year if buy_dates else pd.Series(dtype=int)
    trades_by_year = buy_year.value_counts().sort_index()

    stats = {
        "signal_entries": float(signal_entries),
        "catchup_entries": float(catchup_entries),
        "closes": float(closes),
        "rebalance_events": float(rebalance_events),
        "rebalance_sell_notional": float(rebalance_sell_notional),
        "rebalance_buy_cash": float(rebalance_buy_cash),
        "forced_liquidation_events": float(forced_liq_events),
        "forced_liquidation_positions": float(forced_liq_positions),
        "forced_liquidation_notional": float(forced_liq_notional),
    }
    executed = int(len(buy_dates))
    return equity_s, executed, trades_by_year, stats
