"""
策略监控台：回测产物（run artifacts）生成与加载。

目标
- 严谨口径：由回测引擎逐日输出 positions_daily（不做 UI 侧推断）
- 产物可复用：UI 读取 run_dir 下的 csv/json 即可复现净值/持仓/交易/选池

目录结构（默认：results/strategy_runs/<strategy_id>/<run_id>/）
- meta.json
- summary.json
- equity.csv
- selection.csv
- positions_daily.csv
- positions_daily_agg.csv
- trades_executed.csv

说明
- 回测引擎：optimize_rotation_score.simulate_periodic_pool_mtm（通过回调拿到逐日持仓/开仓事件）
- 本模块不依赖 PyQt，仅供 UI/脚本调用。
"""

from __future__ import annotations

from bisect import bisect_right
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.tseries.offsets import Week

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf
from sweep_u192_monthly_regime_gate import _load_universe_and_names, _merge_eligibility


DEFAULT_RUNS_ROOT = REPO_ROOT / "results" / "strategy_runs"


def _rf_factor(annual_rate: float, days: int) -> float:
    r = float(annual_rate)
    if (not np.isfinite(r)) or r <= 0 or days <= 0:
        return 1.0
    return float((1.0 + r) ** (float(days) / 365.25))


def _split_codes(s: object) -> List[str]:
    codes = [c.strip() for c in str(s or "").split(",") if str(c).strip()]
    return [str(c) for c in codes]


def _build_targets_by_date(
    *,
    trading_dates: List[pd.Timestamp],
    selection_df: pd.DataFrame,
    pool_size: int,
) -> Dict[pd.Timestamp, List[str]]:
    """
    从 simulate_periodic_pool_mtm 的 selection_df 构造“每个交易日每个 slot 的 target_code”。
    - 优先用 core+satellite（能反映锁仓情况下的真实 slot 分配）
    - fallback 用 selected
    """
    if selection_df.empty:
        raise ValueError("selection_df 为空")
    if "date" not in selection_df.columns:
        raise ValueError("selection_df 缺少 date 列")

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
            selected = _split_codes(r.get("selected", ""))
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


def _load_weekly_gate_series(path: Path | str) -> pd.DataFrame:
    """
    Load weekly indicators (W-FRI labeled) and compute BASICTREND_DOWN_SHORT gate flag.

    Gate flag definition (用户确认的“空趋势=2”口径)：
    BASICTREND_DOWN_SHORT = (DMN>DMP) & (ADX>DMP) & (close<MA30) & (MA60.diff()<0)
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"weekly file not found: {p}")
    df = pd.read_csv(p)
    if "date" not in df.columns:
        raise ValueError(f"weekly file missing 'date' column: {p}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"weekly file empty after date parse: {p}")

    required = {"DMP", "DMN", "ADX", "MA30", "MA60", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"weekly file missing columns {sorted(missing)}: {p}")

    dmp = pd.to_numeric(df["DMP"], errors="coerce")
    dmn = pd.to_numeric(df["DMN"], errors="coerce")
    adx = pd.to_numeric(df["ADX"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    ma30 = pd.to_numeric(df["MA30"], errors="coerce")
    ma60 = pd.to_numeric(df["MA60"], errors="coerce")
    ma60_slope = ma60.diff()

    down = (dmn > dmp) & (adx > dmp) & (close < ma30) & (ma60_slope < 0)
    out = pd.DataFrame(
        {
            "date": df["date"].astype("datetime64[ns]"),
            "ADX": adx.astype(float),
            "BASICTREND_DOWN_SHORT": down.fillna(False).astype(int),
        }
    )
    return out.sort_values("date").reset_index(drop=True)


def _asof_pick_weekly_row(weekly: pd.DataFrame, asof: pd.Timestamp) -> Optional[pd.Series]:
    if weekly is None or weekly.empty:
        return None
    w = weekly
    pos = int(w["date"].searchsorted(pd.to_datetime(asof), side="right") - 1)
    if pos < 0:
        return None
    return w.iloc[pos]


def _asof_pick_daily_row(daily: pd.DataFrame, asof: pd.Timestamp) -> Optional[pd.Series]:
    if daily is None or daily.empty:
        return None
    d = daily
    pos = int(d["date"].searchsorted(pd.to_datetime(asof), side="right") - 1)
    if pos < 0:
        return None
    return d.iloc[pos]


def _load_daily_trend_adx_series(processed_dir: Path | str, *, code: str) -> pd.DataFrame:
    """
    Load daily indicators for gate code and expose:
      - date
      - BASICTREND
      - ADX
    """
    ind = ors.load_indicators(str(processed_dir), [str(code)], extra_cols=["BASICTREND", "ADX"])
    df = ind.get(str(code))
    if df is None or df.empty:
        raise ValueError(f"daily gate indicators empty: {code}")
    for col in ["BASICTREND", "ADX"]:
        if col not in df.columns:
            raise ValueError(f"daily gate missing column {col}: {code}")
    out = (
        df[["BASICTREND", "ADX"]]
        .copy()
        .reset_index()
        .rename(columns={"index": "date"})
        .rename(columns={"date": "date"})
    )
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    out["BASICTREND"] = pd.to_numeric(out["BASICTREND"], errors="coerce")
    out["ADX"] = pd.to_numeric(out["ADX"], errors="coerce")
    return out


def _gate_attack_from_daily_row(
    row: Optional[pd.Series],
    daily: pd.DataFrame,
    *,
    adx_th: float,
    adx_up_days: int,
) -> Tuple[bool, dict]:
    """
    Daily gate rule (user-confirmed):
      attack iff BASICTREND>0 AND ADX>adx_th AND ADX is rising (ADX[t]-ADX[t-adx_up_days] > 0).
    """
    if row is None or daily is None or daily.empty:
        return False, {
            "daily_date_used": "",
            "daily_basictre": np.nan,
            "daily_adx": np.nan,
            "daily_adx_up": 0,
        }

    used = pd.to_datetime(row.get("date"))
    basictre = float(pd.to_numeric(row.get("BASICTREND", np.nan), errors="coerce"))
    adx = float(pd.to_numeric(row.get("ADX", np.nan), errors="coerce"))

    up = False
    try:
        pos = int(daily["date"].searchsorted(pd.to_datetime(used), side="right") - 1)
        prev_pos = int(pos - int(adx_up_days))
        if pos >= 0 and prev_pos >= 0:
            adx_prev = float(pd.to_numeric(daily.iloc[prev_pos].get("ADX", np.nan), errors="coerce"))
            if np.isfinite(adx) and np.isfinite(adx_prev) and float(adx) - float(adx_prev) > 0:
                up = True
    except Exception:
        up = False

    attack = bool(np.isfinite(basictre) and basictre > 0 and np.isfinite(adx) and float(adx) > float(adx_th) and up)
    return attack, {
        "daily_date_used": (used.date().isoformat() if pd.notna(used) else ""),
        "daily_basictre": basictre,
        "daily_adx": adx,
        "daily_adx_up": 1 if up else 0,
    }


def _gate_state_from_weekly_row(row: Optional[pd.Series], *, adx_th: float) -> str:
    """
    Gate rule:
    - if down_short==1 and ADX < adx_th -> defense
    - else -> attack
    """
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
    """
    For each trading week, use *previous* Friday-labeled weekly indicator to decide regime for next week.
    This avoids look-ahead: "上周五收盘后决定本周"。
    """
    dates = pd.to_datetime(pd.Index(trading_dates)).sort_values()
    if dates.empty:
        return {}, pd.DataFrame()

    iso = dates.isocalendar()
    keys = list(zip(iso["year"].astype(int).tolist(), iso["week"].astype(int).tolist()))

    regime_by_date: Dict[pd.Timestamp, str] = {}
    rows: List[dict] = []

    start = 0
    while start < len(dates):
        y, w = keys[start]
        end = start
        while end < len(dates) and keys[end] == (y, w):
            end += 1
        block = dates[start:end]
        week_start = pd.to_datetime(block[0])
        week_end = pd.to_datetime(block[-1])

        decision_label = pd.to_datetime(week_start - Week(weekday=4))  # prev week Fri label
        wrow = _asof_pick_weekly_row(weekly_000905, decision_label)
        if wrow is None:
            weekly_date = pd.NaT
            weekly_adx = np.nan
            down_short = 0
            state = "attack"
        else:
            weekly_date = pd.to_datetime(wrow["date"])
            weekly_adx = float(pd.to_numeric(wrow.get("ADX", np.nan), errors="coerce"))
            down_short = int(pd.to_numeric(wrow.get("BASICTREND_DOWN_SHORT", 0), errors="coerce") or 0)
            state = _gate_state_from_weekly_row(wrow, adx_th=float(adx_th))

        for d in block:
            regime_by_date[pd.to_datetime(d)] = str(state)

        rows.append(
            {
                "week_start": week_start.date().isoformat(),
                "week_end": week_end.date().isoformat(),
                "decision_label": decision_label.date().isoformat(),
                "weekly_date_used": (weekly_date.date().isoformat() if pd.notna(weekly_date) else ""),
                "weekly_adx": weekly_adx,
                "BASICTREND_DOWN_SHORT": int(down_short),
                "state": str(state),
            }
        )

        start = end

    gate_df = pd.DataFrame(rows)
    if not gate_df.empty:
        gate_df = gate_df.sort_values("week_start").reset_index(drop=True)
    return regime_by_date, gate_df


def _build_weekly_three_state_regime_by_date(
    *,
    trading_dates: List[pd.Timestamp],
    weekly_000905: pd.DataFrame,
    weekly_adx_th: float,
    daily_gate: pd.DataFrame,
    daily_adx_th: float,
    daily_adx_up_days: int,
) -> Tuple[Dict[pd.Timestamp, str], pd.DataFrame]:
    """
    Three-state regime:
      1) Defense: weekly 000905 gate (down_short==1 and weekly_ADX<weekly_adx_th)
      2) Otherwise, decide Attack vs Balanced using daily gate code:
         BASICTREND>0 and ADX>daily_adx_th and ADX rising (adx_up_days).

    Decision timing: after Friday close, apply to next week ("上周五收盘后决定本周/下周")。
    """
    dates = pd.to_datetime(pd.Index(trading_dates)).sort_values()
    if dates.empty:
        return {}, pd.DataFrame()

    iso = dates.isocalendar()
    keys = list(zip(iso["year"].astype(int).tolist(), iso["week"].astype(int).tolist()))

    regime_by_date: Dict[pd.Timestamp, str] = {}
    rows: List[dict] = []

    start = 0
    while start < len(dates):
        y, w = keys[start]
        end = start
        while end < len(dates) and keys[end] == (y, w):
            end += 1
        block = dates[start:end]
        week_start = pd.to_datetime(block[0])
        week_end = pd.to_datetime(block[-1])

        decision_label = pd.to_datetime(week_start - Week(weekday=4))  # prev week Fri label

        wrow = _asof_pick_weekly_row(weekly_000905, decision_label)
        if wrow is None:
            weekly_date = pd.NaT
            weekly_adx = np.nan
            down_short = 0
            weekly_state = "attack"
        else:
            weekly_date = pd.to_datetime(wrow["date"])
            weekly_adx = float(pd.to_numeric(wrow.get("ADX", np.nan), errors="coerce"))
            down_short = int(pd.to_numeric(wrow.get("BASICTREND_DOWN_SHORT", 0), errors="coerce") or 0)
            weekly_state = _gate_state_from_weekly_row(wrow, adx_th=float(weekly_adx_th))

        drow = _asof_pick_daily_row(daily_gate, decision_label)
        is_attack, daily_info = _gate_attack_from_daily_row(
            drow, daily_gate, adx_th=float(daily_adx_th), adx_up_days=int(daily_adx_up_days)
        )

        if weekly_state == "defense":
            state = "defense"
        else:
            state = "attack" if bool(is_attack) else "balanced"

        for d in block:
            regime_by_date[pd.to_datetime(d)] = str(state)

        rows.append(
            {
                "week_start": week_start.date().isoformat(),
                "week_end": week_end.date().isoformat(),
                "decision_label": decision_label.date().isoformat(),
                "weekly_date_used": (weekly_date.date().isoformat() if pd.notna(weekly_date) else ""),
                "weekly_adx": weekly_adx,
                "BASICTREND_DOWN_SHORT": int(down_short),
                "weekly_state": str(weekly_state),
                **daily_info,
                "state": str(state),
            }
        )

        start = end

    gate_df = pd.DataFrame(rows)
    if not gate_df.empty:
        gate_df = gate_df.sort_values("week_start").reset_index(drop=True)
    return regime_by_date, gate_df


def _detect_forced_end_close_keys(
    *,
    indicators: Dict[str, pd.DataFrame],
    calendar: List[pd.Timestamp],
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
) -> set[Tuple[str, int]]:
    """
    识别“样本末端强制平仓”的 trade key：(code, buy_idx)。
    规则：sell_idx == last_idx 且 last_date 的 POSITION>=50（说明并未触发卖出条件）。
    """
    if not calendar:
        return set()
    last_idx = int(len(calendar) - 1)
    last_date = pd.to_datetime(calendar[last_idx])
    out: set[Tuple[str, int]] = set()

    for (code, buy_idx), (sell_idx, _factor) in trade_lookup_idx.items():
        if int(sell_idx) != int(last_idx):
            continue
        df = indicators.get(str(code))
        if df is None or "POSITION" not in df.columns:
            continue
        try:
            pos = pd.to_numeric(df["POSITION"], errors="coerce")
            if last_date in pos.index:
                v = float(pos.loc[last_date])
            else:
                v = float(pos.loc[:last_date].iloc[-1])
        except Exception:
            continue
        if np.isfinite(v) and float(v) >= 50.0:
            out.add((str(code), int(buy_idx)))
    return out


@dataclass
class _SlotState:
    target_code: str = ""
    holding_code: str = ""
    shares: float = 0.0
    cash: float = 0.0
    sell_idx: Optional[int] = None
    buy_idx: Optional[int] = None

    @property
    def is_open(self) -> bool:
        return bool(self.holding_code and np.isfinite(float(self.shares)) and float(self.shares) > 0)


def _slot_value(slot: _SlotState, *, t_idx: int, close_matrix: Dict[str, np.ndarray]) -> float:
    v = float(slot.cash) if np.isfinite(float(slot.cash)) else 0.0
    if slot.is_open:
        px = float(close_matrix[str(slot.holding_code)][int(t_idx)])
        if np.isfinite(px) and px > 0:
            v += float(slot.shares) * float(px)
    return float(v)


def _simulate_monthly_eqw_rebalance(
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
    force_close_end_keys: Optional[set[Tuple[str, int]]] = None,
    monthly_rebalance: bool = True,
    code_to_name: Optional[Dict[str, str]] = None,
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame, Dict[str, float], pd.DataFrame]:
    """
    组合层仿真：4个slot（各自现金+持仓shares），月度等权再平衡。

    返回：
    - equity: pd.Series(index=trading_dates)
    - positions_daily: 每日每slot持仓（用于监控台）
    - rebalance_events: 再平衡事件明细
    - stats: 汇总计数（信号开平仓 + 再平衡次数/买卖/名义额）
    - trades_signal: 信号开仓列表（用于监控台“交易”页；ret_pct 为“信号窗口收益(含fee)”）
    """
    code_to_name = code_to_name or {}
    fee = float(np.clip(float(single_side_fee), 0.0, 0.5))
    cash_rate = float(cash_annual_rate) if np.isfinite(float(cash_annual_rate)) else 0.0
    force_close_end_keys = set(force_close_end_keys or set())

    # (code, buy_idx) -> sell_idx use (None means no sell / keep open)
    # Also build per-code sorted trade intervals so that when a code becomes selected
    # while its underlying signal is already "in position", we can enter on selection day
    # instead of waiting for the next buy signal (avoids "空仓等待" despite POSITION>=50).
    intervals_by_code: Dict[str, List[Tuple[int, Optional[int]]]] = {}
    buy_idx_list_by_code: Dict[str, List[int]] = {}
    for (code, buy_idx), (sell_idx, _factor) in trade_lookup_idx.items():
        c = str(code)
        bi = int(buy_idx)
        si = None if (c, bi) in force_close_end_keys else int(sell_idx)
        intervals_by_code.setdefault(c, []).append((bi, si))
    for c, lst in intervals_by_code.items():
        lst.sort(key=lambda x: x[0])
        buy_idx_list_by_code[c] = [int(bi) for bi, _si in lst]

    def _active_trade_at(code: str, t_idx: int) -> Optional[Tuple[int, Optional[int]]]:
        """
        返回 (signal_buy_idx, signal_sell_idx_use)。
        逻辑：buy_idx <= t_idx < sell_idx（sell_idx=None 表示持续持仓）。
        """
        lst = intervals_by_code.get(str(code))
        if not lst:
            return None
        buys = buy_idx_list_by_code[str(code)]
        j = int(bisect_right(buys, int(t_idx)) - 1)
        if j < 0:
            return None
        bi, si = lst[j]
        if si is None:
            return (int(bi), None)
        if int(t_idx) < int(si):
            return (int(bi), int(si))
        return None

    slots: List[_SlotState] = [_SlotState(cash=1.0 / float(pool_size)) for _ in range(int(pool_size))]
    month_reb = set(_monthly_rebalance_dates(trading_dates)) if bool(monthly_rebalance) else set()

    positions_rows: List[Dict[str, Any]] = []
    reb_rows: List[Dict[str, Any]] = []
    trade_rows: List[Dict[str, Any]] = []
    open_trades_by_slot: Dict[int, int] = {}  # slot->row index in trade_rows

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

    for d in dates:
        t_idx = int(date_to_idx[pd.to_datetime(d)])

        # cash interest accrual on each slot cash (自然日)
        if prev_date is not None and cash_rate > 0:
            gap = int((pd.to_datetime(d) - pd.to_datetime(prev_date)).days)
            if gap > 0:
                rf = _rf_factor(cash_rate, gap)
                for s in slots:
                    s.cash = float(s.cash) * float(rf)

        # update targets
        targets = targets_by_date.get(pd.to_datetime(d), [""] * int(pool_size))
        for i in range(int(pool_size)):
            slots[i].target_code = str(targets[i] if i < len(targets) else "").strip()

        # close on sell_idx
        for i, s in enumerate(slots):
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
            signal_closes += 1

            # finalize trade row
            ridx = open_trades_by_slot.pop(int(i) + 1, None)
            if ridx is not None and 0 <= int(ridx) < len(trade_rows):
                trade_rows[int(ridx)]["sell_date"] = pd.to_datetime(d).date().isoformat()

        # open signals for flat slots (all-in using slot cash)
        for i, s in enumerate(slots):
            if s.is_open:
                continue
            code = str(s.target_code)
            if not code:
                continue
            active = _active_trade_at(str(code), int(t_idx))
            if active is None:
                continue
            signal_buy_idx, sell_idx_use = active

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
            signal_opens += 1

            buy_date = pd.to_datetime(d).date().isoformat()
            sell_date = ""
            if sell_idx_use is not None and 0 <= int(sell_idx_use) < len(dates):
                sell_date = pd.to_datetime(dates[int(sell_idx_use)]).date().isoformat()
            # signal window return (includes entry/exit fee); for open-ended trades, keep NaN
            ret_pct = np.nan
            hold_days_trading = None
            hold_days_calendar = None
            if sell_idx_use is not None:
                px1 = float(close_matrix[str(code)][int(sell_idx_use)])
                if np.isfinite(px1) and px1 > 0:
                    factor = float(px1) / float(px0) * float(1.0 - fee) * float(1.0 - fee)
                    ret_pct = (factor - 1.0) * 100.0
                hold_days_trading = int(int(sell_idx_use) - int(t_idx))
                hold_days_calendar = int((pd.to_datetime(sell_date) - pd.to_datetime(buy_date)).days) if sell_date else None

            row_idx = len(trade_rows)
            open_trades_by_slot[int(i) + 1] = int(row_idx)
            trade_rows.append(
                {
                    "code": str(code),
                    "name": code_to_name.get(str(code), ""),
                    "slot": int(i) + 1,
                    "is_core": bool(i < int(core_slots)),
                    "buy_date": buy_date,
                    "sell_date": sell_date,
                    "entry_price": float(px0),
                    "entry_cash": float(spend),
                    "ret_pct": float(ret_pct) if np.isfinite(ret_pct) else np.nan,
                    "hold_days_trading": hold_days_trading,
                    "hold_days_calendar": hold_days_calendar,
                    "entry_reason": "signal" if int(signal_buy_idx) == int(t_idx) else "catchup",
                }
            )

        # monthly equal-weight rebalance across slots
        if bool(monthly_rebalance) and pd.to_datetime(d) in month_reb:
            values_pre = [_slot_value(s, t_idx=t_idx, close_matrix=close_matrix) for s in slots]
            equity_pre = float(sum(values_pre))
            if np.isfinite(equity_pre) and equity_pre > 0:
                target = float(equity_pre) / float(pool_size)

                cash_pool = 0.0
                sold_notional = 0.0
                buy_cash = 0.0
                buy_ops = 0
                sell_ops = 0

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
                        sell_ops += 1
                    else:
                        move = float(min(float(excess), float(s.cash)))
                        if move <= 1e-12:
                            continue
                        s.cash = float(s.cash) - float(move)
                        cash_pool += float(move)

                # fill deficits
                values_mid = [_slot_value(s, t_idx=t_idx, close_matrix=close_matrix) for s in slots]
                deficits_cash: List[Tuple[_SlotState, float]] = []
                deficits_open: List[Tuple[_SlotState, float]] = []
                for s, v in zip(slots, values_mid):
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
                            buy_ops += 1

                # leftover stays in slot1
                if cash_pool > 1e-12:
                    slots[0].cash = float(slots[0].cash) + float(cash_pool)
                    cash_pool = 0.0

                rebalance_events += 1
                rebalance_sells += int(sell_ops)
                rebalance_buys += int(buy_ops)
                rebalance_sell_notional += float(sold_notional)
                rebalance_buy_cash += float(buy_cash)
                reb_rows.append(
                    {
                        "date": pd.to_datetime(d).date().isoformat(),
                        "equity_pre": float(equity_pre),
                        "target_per_slot": float(target),
                        "sell_notional": float(sold_notional),
                        "buy_cash": float(buy_cash),
                        "sell_ops": int(sell_ops),
                        "buy_ops": int(buy_ops),
                        "fee": float(fee),
                        "fee_est": float(sold_notional) * float(fee) + float(buy_cash) * float(fee),
                    }
                )

        # end-of-day equity & positions rows
        equity = float(sum(_slot_value(s, t_idx=t_idx, close_matrix=close_matrix) for s in slots))
        equity_vals.append(equity)

        for i, s in enumerate(slots):
            is_open = bool(s.is_open)
            target_code = str(s.target_code)
            holding_code = str(s.holding_code) if is_open else "CASH"
            tname = code_to_name.get(target_code, "") if target_code else ""
            hname = code_to_name.get(holding_code, "") if holding_code != "CASH" else "CASH"

            buy_date = ""
            sell_date = ""
            if is_open and s.buy_idx is not None and 0 <= int(s.buy_idx) < len(dates):
                buy_date = pd.to_datetime(dates[int(s.buy_idx)]).date().isoformat()
            if is_open and s.sell_idx is not None and 0 <= int(s.sell_idx) < len(dates):
                sell_date = pd.to_datetime(dates[int(s.sell_idx)]).date().isoformat()

            v = _slot_value(s, t_idx=t_idx, close_matrix=close_matrix)
            w = float(v) / float(equity) if (np.isfinite(v) and np.isfinite(equity) and equity > 0) else np.nan
            positions_rows.append(
                {
                    "date": pd.to_datetime(d).date().isoformat(),
                    "t_idx": int(t_idx),
                    "slot": int(i) + 1,
                    "is_core": bool(i < int(core_slots)),
                    "target_code": target_code,
                    "target_name": tname,
                    "is_open": bool(is_open),
                    "holding_code": holding_code,
                    "holding_name": hname,
                    "shares": float(s.shares),
                    "cash": float(s.cash),
                    "value": float(v),
                    "weight": float(w),
                    "open_buy_date": buy_date,
                    "open_sell_date": sell_date,
                }
            )

        prev_date = pd.to_datetime(d)

    equity_s = pd.Series(equity_vals, index=dates, name="equity").astype(float)
    pos_df = pd.DataFrame(positions_rows)
    reb_df = pd.DataFrame(reb_rows)
    trades_df = pd.DataFrame(trade_rows)

    stats = {
        "signal_opens": int(signal_opens),
        "signal_closes": int(signal_closes),
        "rebalance_events": int(rebalance_events),
        "rebalance_buys": int(rebalance_buys),
        "rebalance_sells": int(rebalance_sells),
        "rebalance_sell_notional": float(rebalance_sell_notional),
        "rebalance_buy_cash": float(rebalance_buy_cash),
    }
    return equity_s, pos_df, reb_df, stats, trades_df


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    strategy_id: str
    created_at: str
    run_dir: str
    start: str
    end: str
    calendar_mode: str
    calendar_code: str
    base_params: str
    trades: str
    processed_dir: str
    cash_annual_rate: float


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_float(x: object, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def _parse_fee_assumption_single_side_fee(text: str, default: float = 0.0001) -> float:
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


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def list_runs(root: Path | str = DEFAULT_RUNS_ROOT) -> List[RunInfo]:
    root_p = Path(root)
    if not root_p.exists():
        return []
    metas = list(root_p.rglob("meta.json"))
    out: List[RunInfo] = []
    for mp in metas:
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            out.append(
                RunInfo(
                    run_id=str(meta.get("run_id", "")),
                    strategy_id=str(meta.get("strategy_id", "")),
                    created_at=str(meta.get("created_at", "")),
                    run_dir=str(mp.parent),
                    start=str(meta.get("start", "")),
                    end=str(meta.get("end", "")),
                    calendar_mode=str(meta.get("calendar_mode") or "legacy"),
                    calendar_code=str(meta.get("calendar_code") or ""),
                    base_params=str(meta.get("base_params_path", "")),
                    trades=str(meta.get("trades_path", "")),
                    processed_dir=str(meta.get("processed_dir", "")),
                    cash_annual_rate=_safe_float(meta.get("cash_annual_rate", 0.0)),
                )
            )
        except Exception:
            continue

    def _sort_key(x: RunInfo) -> tuple:
        # created_at: ISO or yyyymmdd_hhmmss; both work with lexical sort for our format
        return (x.created_at, x.run_id)

    out.sort(key=_sort_key, reverse=True)
    return out


def load_run(run_dir: Path | str) -> Dict[str, Any]:
    p = Path(run_dir)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    summary = json.loads((p / "summary.json").read_text(encoding="utf-8"))
    equity = pd.read_csv(p / "equity.csv", dtype={"date": str})
    equity_live = pd.read_csv(p / "equity_live.csv", dtype={"date": str}) if (p / "equity_live.csv").exists() else None
    selection = pd.read_csv(p / "selection.csv", dtype=str)
    weekly_gate = pd.read_csv(p / "weekly_gate.csv") if (p / "weekly_gate.csv").exists() else None
    positions_daily = pd.read_csv(
        p / "positions_daily.csv",
        keep_default_na=False,
        dtype={
            "date": str,
            "target_code": str,
            "holding_code": str,
            "open_buy_date": str,
            "open_sell_date": str,
        },
    )
    positions_daily_live = (
        pd.read_csv(
            p / "positions_daily_live.csv",
            keep_default_na=False,
            dtype={
                "date": str,
                "target_code": str,
                "holding_code": str,
                "open_buy_date": str,
                "open_sell_date": str,
            },
        )
        if (p / "positions_daily_live.csv").exists()
        else None
    )
    positions_daily_agg = pd.read_csv(
        p / "positions_daily_agg.csv",
        dtype={"date": str, "holding_code": str},
    )
    positions_daily_agg_live = (
        pd.read_csv(
            p / "positions_daily_agg_live.csv",
            dtype={"date": str, "holding_code": str},
        )
        if (p / "positions_daily_agg_live.csv").exists()
        else None
    )
    trades = pd.read_csv(
        p / "trades_executed.csv",
        dtype={"code": str, "buy_date": str, "sell_date": str},
    )
    trades_live = (
        pd.read_csv(
            p / "trades_executed_live.csv",
            dtype={"code": str, "buy_date": str, "sell_date": str},
        )
        if (p / "trades_executed_live.csv").exists()
        else None
    )

    rebalance_events = pd.read_csv(p / "rebalance_events.csv", dtype={"date": str}) if (p / "rebalance_events.csv").exists() else None
    rebalance_events_live = (
        pd.read_csv(p / "rebalance_events_live.csv", dtype={"date": str}) if (p / "rebalance_events_live.csv").exists() else None
    )
    return {
        "meta": meta,
        "summary": summary,
        "equity": equity,
        "equity_live": equity_live,
        "selection": selection,
        "weekly_gate": weekly_gate,
        "positions_daily": positions_daily,
        "positions_daily_live": positions_daily_live,
        "positions_daily_agg": positions_daily_agg,
        "positions_daily_agg_live": positions_daily_agg_live,
        "trades": trades,
        "trades_live": trades_live,
        "rebalance_events": rebalance_events,
        "rebalance_events_live": rebalance_events_live,
    }


def export_weekly_switch_run_artifacts(
    *,
    attack_params_path: Path | str,
    defense_params_path: Path | str,
    weekly_000905_path: Path | str,
    trades_path: Path | str,
    processed_dir: Path | str,
    start: str,
    end: str,
    cash_annual_rate: float = 0.015,
    runs_root: Path | str = DEFAULT_RUNS_ROOT,
    strategy_id: str = "u192_monthly_weekly_switch_soft",
    adx_th: float = 40.0,
    calendar_mode: str = "union",
    calendar_code: str = "000300",
    run_id: Optional[str] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    周度攻守切换（soft）策略的 run artifacts 导出。

    核心：
    - attack/defense 两套“月度(period_end)选池 + 月度等权再平衡”各自生成 targets_by_date
    - 每周用 000905 的周线 down_short + ADX 决定当周使用哪套 targets
    - soft 口径：不强制平仓，持仓仅按原信号卖出；空槽/新开仓按当周 targets
    """

    def _log(msg: str) -> None:
        if log is not None:
            try:
                log(msg)
            except Exception:
                pass

    attack_params_path = Path(attack_params_path)
    defense_params_path = Path(defense_params_path)
    weekly_000905_path = Path(weekly_000905_path)
    trades_path = Path(trades_path)
    processed_dir = Path(processed_dir)
    runs_root = Path(runs_root)

    for p in (attack_params_path, defense_params_path, weekly_000905_path, trades_path, processed_dir):
        if not p.exists():
            raise FileNotFoundError(f"路径不存在: {p}")

    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)
    if start_ts >= end_ts:
        raise ValueError("start 必须 < end")

    base_attack = json.loads(attack_params_path.read_text(encoding="utf-8"))
    base_def = json.loads(defense_params_path.read_text(encoding="utf-8"))
    sel_attack = base_attack.get("selection") or {}
    sel_def = base_def.get("selection") or {}
    if not isinstance(sel_attack, dict) or not isinstance(sel_def, dict):
        raise ValueError("params.selection 格式不正确（应为 dict）")

    frequency = str(base_attack.get("frequency") or "monthly")
    rebalance_timing = str(base_attack.get("rebalance_timing") or "period_end")
    pool_size = int(base_attack.get("pool_size", 4))

    weights_attack = ors.normalize_weights({str(k): float(v) for k, v in (sel_attack.get("weights") or {}).items()})
    weights_def = ors.normalize_weights({str(k): float(v) for k, v in (sel_def.get("weights") or {}).items()})
    if not weights_attack or not weights_def:
        raise ValueError("attack/defense weights 为空")

    core_slots = int(sel_attack.get("core_slots", 0))
    corr_with_core = bool(sel_attack.get("corr_with_core", True))
    corr_lookback = int(sel_attack.get("corr_lookback", 120))
    corr_threshold = float(sel_attack.get("corr_threshold", 0.95))
    buffer_base = int(sel_attack.get("buffer", 6))
    score_keep_delta = float(sel_attack.get("score_keep_delta", 0.0))
    min_hold_rebalances = int(sel_attack.get("min_hold_rebalances", 0))
    smooth_window = int(sel_attack.get("smooth_window", 20))
    poshold_source = str(sel_attack.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel_attack.get("position_hold_threshold", 50.0))

    fee_assumption = str(base_attack.get("fee_assumption") or "")
    single_side_fee = _parse_fee_assumption_single_side_fee(fee_assumption, default=0.0001)

    strat = sel_attack.get("strategy_features", {}) if isinstance(sel_attack.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 1095))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades_tstat = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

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

    _log("加载交易明细与指数名称映射…")
    universe, code_to_name = _load_universe_and_names(str(trades_path))
    trades_all_global = ors.load_trades(str(trades_path), universe=universe)
    if not trades_all_global:
        raise RuntimeError("交易明细为空，无法回测")

    _log("加载指标数据…")
    indicators = ors.load_indicators(str(processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source=str(poshold_source),
        position_hold_threshold=float(position_hold_threshold),
    )

    _log("准备窗口（交易日历/相关性/候选池有效性统计）…")
    prep = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=start_ts,
        end_cut=end_ts,
        frequency=str(frequency),
        rebalance_timing=str(rebalance_timing),
        corr_lookback=int(corr_lookback),
        smooth_window=int(smooth_window),
        str_lookback_days=int(str_lookback_days),
        str_shrink_k=float(str_shrink_k),
        str_min_trades=int(str_min_trades_tstat),
        elig_min_trades=int(elig_min_trades),
        calendar_mode=str(calendar_mode or "union"),
        calendar_code=str(calendar_code or "000300"),
    )

    _log("构造 TopK 候选池（effectiveness_rank）并合并 eligibility…")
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

    def _simulate_selection(weights: Dict[str, float]) -> Tuple[pd.DataFrame, float]:
        _eq_tmp, selection_df, _met_tmp, _executed_tmp, turnover_avg, _by_year = ors.simulate_periodic_pool_mtm(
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
            cash_annual_rate=0.0,
        )
        return selection_df, float(turnover_avg)

    _log("运行选池：attack…")
    sel_attack_df, turnover_attack = _simulate_selection(weights_attack)
    _log("运行选池：defense…")
    sel_def_df, turnover_def = _simulate_selection(weights_def)

    _log("构造 targets_by_date…")
    targets_attack = _build_targets_by_date(trading_dates=prep.calendar, selection_df=sel_attack_df, pool_size=int(pool_size))
    targets_def = _build_targets_by_date(trading_dates=prep.calendar, selection_df=sel_def_df, pool_size=int(pool_size))

    _log("加载周线 gate（000905）并生成周度 regime…")
    weekly_series = _load_weekly_gate_series(weekly_000905_path)
    regime_by_date, weekly_gate_df = _build_weekly_regime_by_date(
        trading_dates=prep.calendar,
        weekly_000905=weekly_series,
        adx_th=float(adx_th),
    )

    _log("合成 per-day targets（soft 切换）…")
    combined_targets: Dict[pd.Timestamp, List[str]] = {}
    for d in pd.to_datetime(prep.calendar):
        st = str(regime_by_date.get(pd.to_datetime(d), "attack"))
        combined_targets[pd.to_datetime(d)] = list(targets_def[pd.to_datetime(d)] if st == "defense" else targets_attack[pd.to_datetime(d)])

    _log("组合层回测：月度等权再平衡（soft 切换）…")
    forced_end_keys = _detect_forced_end_close_keys(
        indicators=prep.indicators, calendar=prep.calendar, trade_lookup_idx=prep.trade_lookup_idx
    )
    eq_series, pos_df, reb_df, stats, trades_df = _simulate_monthly_eqw_rebalance(
        trading_dates=prep.calendar,
        targets_by_date=combined_targets,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        cash_annual_rate=float(cash_annual_rate),
        single_side_fee=float(single_side_fee),
        force_close_end_keys=set(),  # 回测口径：按 trades 的 end 强平
        monthly_rebalance=True,
        code_to_name=code_to_name,
    )
    eq_series_live, pos_live, reb_live, stats_live, trades_live = _simulate_monthly_eqw_rebalance(
        trading_dates=prep.calendar,
        targets_by_date=combined_targets,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        cash_annual_rate=float(cash_annual_rate),
        single_side_fee=float(single_side_fee),
        force_close_end_keys=set(forced_end_keys),  # 贴近实盘：忽略样本末端强平
        monthly_rebalance=True,
        code_to_name=code_to_name,
    )

    metrics = ors.compute_mtm_metrics(eq_series)
    metrics_live = ors.compute_mtm_metrics(eq_series_live)
    executed = int(stats.get("signal_opens", 0))

    created_at = datetime.now().isoformat(timespec="seconds")
    rid = run_id or _now_ts()
    run_dir = Path(runs_root) / str(strategy_id) / str(rid)
    ensure_dir(run_dir)

    def _equity_frame(s: pd.Series) -> pd.DataFrame:
        ss = pd.to_numeric(s, errors="coerce").dropna().astype(float)
        if ss.empty:
            return pd.DataFrame(columns=["date", "equity", "drawdown"])
        dd = ss / ss.cummax() - 1.0
        return pd.DataFrame({"date": ss.index.date.astype(str), "equity": ss.values, "drawdown": dd.values})

    eq_out = _equity_frame(eq_series)
    eq_live_out = _equity_frame(eq_series_live)

    # weekly selection table for UI
    sel_rows: List[Dict[str, Any]] = []

    def _join_codes(codes: List[str]) -> str:
        return ",".join([str(c).strip() for c in codes if str(c).strip()])

    def _with_names(codes: List[str]) -> str:
        pairs = [f"{c}:{code_to_name.get(str(c),'')}" for c in codes if str(c).strip()]
        return ",".join(pairs)

    if weekly_gate_df is not None and not weekly_gate_df.empty:
        for _, r in weekly_gate_df.iterrows():
            ws = pd.to_datetime(str(r.get("week_start"))).date().isoformat()
            week_start = pd.to_datetime(str(r.get("week_start")))
            if week_start not in combined_targets:
                # weekly_gate_df uses date strings; align to trading calendar
                try:
                    week_start = pd.to_datetime(ws)
                except Exception:
                    continue
            codes = combined_targets.get(pd.to_datetime(week_start), [""] * int(pool_size))
            codes = [str(c).strip() for c in list(codes)[: int(pool_size)]]
            core_codes = codes[: int(core_slots)]
            sat_codes = codes[int(core_slots) : int(pool_size)]
            sel_rows.append(
                {
                    "date": ws,
                    "decision_date": str(r.get("decision_label", "")),
                    "state": str(r.get("state", "")),
                    "core": _join_codes(core_codes),
                    "satellite": _join_codes(sat_codes),
                    "selected": _join_codes(codes),
                    "core_named": _with_names(core_codes),
                    "satellite_named": _with_names(sat_codes),
                    "selected_named": _with_names(codes),
                    "week_end": str(r.get("week_end", "")),
                    "weekly_date_used": str(r.get("weekly_date_used", "")),
                    "weekly_adx": r.get("weekly_adx", ""),
                    "BASICTREND_DOWN_SHORT": r.get("BASICTREND_DOWN_SHORT", ""),
                }
            )

    sel_out = pd.DataFrame(sel_rows)

    # positions (agg)
    if not pos_df.empty:
        pos_df = pos_df.sort_values(["date", "slot"]).reset_index(drop=True)
    if not pos_live.empty:
        pos_live = pos_live.sort_values(["date", "slot"]).reset_index(drop=True)

    pos_agg = pd.DataFrame(columns=["date", "holding_code", "holding_name", "weight", "value"])
    if not pos_df.empty:
        pos_agg = (
            pos_df.groupby(["date", "holding_code", "holding_name"], as_index=False)[["weight", "value"]]
            .sum()
            .sort_values(["date", "weight"], ascending=[True, False])
        )

    pos_agg_live = pd.DataFrame(columns=["date", "holding_code", "holding_name", "weight", "value"])
    if not pos_live.empty:
        pos_agg_live = (
            pos_live.groupby(["date", "holding_code", "holding_name"], as_index=False)[["weight", "value"]]
            .sum()
            .sort_values(["date", "weight"], ascending=[True, False])
        )

    if not trades_df.empty:
        trades_df = trades_df.sort_values(["buy_date", "slot", "code"]).reset_index(drop=True)
    if not trades_live.empty:
        trades_live = trades_live.sort_values(["buy_date", "slot", "code"]).reset_index(drop=True)

    state_counts = {}
    if weekly_gate_df is not None and not weekly_gate_df.empty and "state" in weekly_gate_df.columns:
        state_counts = {str(k): int(v) for k, v in weekly_gate_df["state"].value_counts().to_dict().items()}

    summary = {
        "metrics": {k: float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float, np.number))},
        "metrics_live": {k: float(v) for k, v in (metrics_live or {}).items() if isinstance(v, (int, float, np.number))},
        "executed_trades": int(executed),
        "turnover_per_rebalance_avg": float(turnover_attack),
        "portfolio": {
            "monthly_eqw_rebalance": True,
            "single_side_fee": float(single_side_fee),
            "cash_annual_rate": float(cash_annual_rate),
            "rebalance_stats": {k: float(v) for k, v in (stats or {}).items() if isinstance(v, (int, float, np.number))},
            "rebalance_stats_live": {
                k: float(v) for k, v in (stats_live or {}).items() if isinstance(v, (int, float, np.number))
            },
            "forced_end_trade_keys": int(len(forced_end_keys)),
        },
        "weekly_switch": {
            "mode": "soft",
            "attack_params_path": os.path.relpath(str(attack_params_path), str(REPO_ROOT)),
            "defense_params_path": os.path.relpath(str(defense_params_path), str(REPO_ROOT)),
            "weekly_000905_path": os.path.relpath(str(weekly_000905_path), str(REPO_ROOT)),
            "adx_th": float(adx_th),
            "rule": "if down_short==1 and weekly_ADX<adx_th -> defense else attack",
            "state_counts": state_counts,
            "turnover_attack": float(turnover_attack),
            "turnover_defense": float(turnover_def),
        },
        "inputs": {
            "frequency": str(frequency),
            "rebalance_timing": str(rebalance_timing),
            "pool_size": int(pool_size),
            "core_slots": int(core_slots),
            "corr_threshold": float(corr_threshold),
            "corr_lookback": int(corr_lookback),
            "buffer": int(buffer_base),
            "score_keep_delta": float(score_keep_delta),
            "min_hold_rebalances": int(min_hold_rebalances),
            "cash_annual_rate": float(cash_annual_rate),
            "single_side_fee": float(single_side_fee),
        },
        "counts": {
            "calendar_days": int(len(prep.calendar)),
            "positions_rows": int(len(pos_df)),
            "trades_rows": int(len(trades_df)),
            "selection_rows": int(len(sel_out)),
            "weekly_gate_rows": int(len(weekly_gate_df)) if weekly_gate_df is not None else 0,
        },
    }

    meta = {
        "run_id": str(rid),
        "strategy_id": str(strategy_id),
        "created_at": str(created_at),
        "start": str(start_ts.date()),
        "end": str(end_ts.date()),
        "calendar_mode": str(calendar_mode or "union"),
        "calendar_code": str(calendar_code or "000300"),
        "base_params_path": os.path.relpath(str(attack_params_path), str(REPO_ROOT)),
        "defense_params_path": os.path.relpath(str(defense_params_path), str(REPO_ROOT)),
        "weekly_000905_path": os.path.relpath(str(weekly_000905_path), str(REPO_ROOT)),
        "trades_path": os.path.relpath(str(trades_path), str(REPO_ROOT)),
        "processed_dir": os.path.relpath(str(processed_dir), str(REPO_ROOT)),
        "cash_annual_rate": float(cash_annual_rate),
        "fee_assumption": fee_assumption,
        "portfolio_rebalance": "monthly_eqw",
    }

    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    eq_out.to_csv(run_dir / "equity.csv", index=False)
    eq_live_out.to_csv(run_dir / "equity_live.csv", index=False)

    # selection: weekly combined
    sel_out.to_csv(run_dir / "selection.csv", index=False)

    # extra transparency artifacts
    weekly_gate_df.to_csv(run_dir / "weekly_gate.csv", index=False)
    sel_attack_df.to_csv(run_dir / "selection_attack.csv", index=False)
    sel_def_df.to_csv(run_dir / "selection_defense.csv", index=False)

    pos_df.to_csv(run_dir / "positions_daily.csv", index=False)
    pos_agg.to_csv(run_dir / "positions_daily_agg.csv", index=False)
    pos_live.to_csv(run_dir / "positions_daily_live.csv", index=False)
    pos_agg_live.to_csv(run_dir / "positions_daily_agg_live.csv", index=False)
    trades_df.to_csv(run_dir / "trades_executed.csv", index=False)
    trades_live.to_csv(run_dir / "trades_executed_live.csv", index=False)
    reb_df.to_csv(run_dir / "rebalance_events.csv", index=False)
    reb_live.to_csv(run_dir / "rebalance_events_live.csv", index=False)

    _log(f"Done: {run_dir}")
    return run_dir


def export_weekly_three_state_run_artifacts(
    *,
    attack_params_path: Path | str,
    balanced_params_path: Path | str,
    defense_params_path: Path | str,
    weekly_000905_path: Path | str,
    trades_path: Path | str,
    processed_dir: Path | str,
    start: str,
    end: str,
    cash_annual_rate: float = 0.015,
    runs_root: Path | str = DEFAULT_RUNS_ROOT,
    strategy_id: str = "u192_monthly_weekly_three_state_soft",
    weekly_adx_th: float = 40.0,
    daily_gate_code: str = "000852",
    daily_adx_th: float = 25.0,
    daily_adx_up_days: int = 1,
    calendar_mode: str = "union",
    calendar_code: str = "000300",
    run_id: Optional[str] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    周度三态切换（soft）策略的 run artifacts 导出。

    三态定义：
    - defense：沿用 000905 周线 down_short + ADX < weekly_adx_th 的防守门控
    - attack vs balanced：在非 defense 的周，用 daily_gate_code（默认 000852）
      的日线 BASICTREND>0 & ADX>daily_adx_th & ADX 1日上行 来决定。

    进攻池（attack selection）的候选池使用“硬过滤/双有效”（str_mean>=min_expect & str_tstat>=min_tstat & n>=N），
    月度更新；均衡池（balanced）沿用 effectiveness_rank 的弱过滤。
    """

    def _log(msg: str) -> None:
        if log is not None:
            try:
                log(msg)
            except Exception:
                pass

    attack_params_path = Path(attack_params_path)
    balanced_params_path = Path(balanced_params_path)
    defense_params_path = Path(defense_params_path)
    weekly_000905_path = Path(weekly_000905_path)
    trades_path = Path(trades_path)
    processed_dir = Path(processed_dir)
    runs_root = Path(runs_root)

    for p in (attack_params_path, balanced_params_path, defense_params_path, weekly_000905_path, trades_path, processed_dir):
        if not p.exists():
            raise FileNotFoundError(f"路径不存在: {p}")

    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)
    if start_ts >= end_ts:
        raise ValueError("start 必须 < end")

    base_attack = json.loads(attack_params_path.read_text(encoding="utf-8"))
    base_bal = json.loads(balanced_params_path.read_text(encoding="utf-8"))
    base_def = json.loads(defense_params_path.read_text(encoding="utf-8"))

    sel_attack = base_attack.get("selection") or {}
    sel_bal = base_bal.get("selection") or {}
    sel_def = base_def.get("selection") or {}
    if not isinstance(sel_attack, dict) or not isinstance(sel_bal, dict) or not isinstance(sel_def, dict):
        raise ValueError("params.selection 格式不正确（应为 dict）")

    frequency = str(base_bal.get("frequency") or base_attack.get("frequency") or "monthly")
    rebalance_timing = str(base_bal.get("rebalance_timing") or base_attack.get("rebalance_timing") or "period_end")
    pool_size = int(base_bal.get("pool_size", base_attack.get("pool_size", 4)))

    weights_attack = ors.normalize_weights({str(k): float(v) for k, v in (sel_attack.get("weights") or {}).items()})
    weights_bal = ors.normalize_weights({str(k): float(v) for k, v in (sel_bal.get("weights") or {}).items()})
    weights_def = ors.normalize_weights({str(k): float(v) for k, v in (sel_def.get("weights") or {}).items()})
    if not weights_attack or not weights_bal or not weights_def:
        raise ValueError("attack/balanced/defense weights 为空")

    # keep portfolio slot meta consistent across states (UI expects 4 slots)
    core_slots = int(sel_bal.get("core_slots", sel_attack.get("core_slots", 0)))
    if int(pool_size) != int(base_attack.get("pool_size", pool_size)) or int(pool_size) != int(base_def.get("pool_size", pool_size)):
        raise ValueError("attack/balanced/defense pool_size 必须一致")

    # selection knobs (prefer balanced as baseline)
    corr_with_core = bool(sel_bal.get("corr_with_core", True))
    corr_lookback = int(sel_bal.get("corr_lookback", 120))
    corr_threshold = float(sel_bal.get("corr_threshold", 0.95))
    buffer_base = int(sel_bal.get("buffer", 6))
    score_keep_delta = float(sel_bal.get("score_keep_delta", 0.0))
    min_hold_rebalances = int(sel_bal.get("min_hold_rebalances", 0))
    smooth_window = int(sel_bal.get("smooth_window", 20))
    poshold_source = str(sel_bal.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel_bal.get("position_hold_threshold", 50.0))

    fee_assumption = str(base_bal.get("fee_assumption") or base_attack.get("fee_assumption") or "")
    single_side_fee = _parse_fee_assumption_single_side_fee(fee_assumption, default=0.0001)

    strat = sel_bal.get("strategy_features", {}) if isinstance(sel_bal.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 1095))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades_tstat = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    # candidate pool configs
    cp_bal = sel_bal.get("candidate_pool", {}) if isinstance(sel_bal.get("candidate_pool", {}), dict) else {}
    cand_topk = int(cp_bal.get("pool_size", 50))
    cand_min_trades = int(cp_bal.get("min_trades", 10))
    cand_max_stale = int(cp_bal.get("max_stale_days", 10))
    cand_min_close_obs = int(cp_bal.get("min_close_obs", 252))
    min_expect = float(cp_bal.get("min_expect", 0.007))
    min_tstat = float(cp_bal.get("min_tstat", 2.0))
    eff_w = cp_bal.get("effectiveness_rank_weights", {}) if isinstance(cp_bal.get("effectiveness_rank_weights", {}), dict) else {}
    cand_w_mean = float(eff_w.get("str_mean", 0.4))
    cand_w_tstat = float(eff_w.get("str_tstat", 0.3))
    cand_w_win = float(eff_w.get("str_win", 0.2))
    cand_w_n = float(eff_w.get("str_n", 0.1))

    _log("加载交易明细与指数名称映射…")
    universe, code_to_name = _load_universe_and_names(str(trades_path))
    trades_all_global = ors.load_trades(str(trades_path), universe=universe)
    if not trades_all_global:
        raise RuntimeError("交易明细为空，无法回测")

    _log("加载指标数据…")
    indicators = ors.load_indicators(str(processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source=str(poshold_source),
        position_hold_threshold=float(position_hold_threshold),
    )

    _log("准备窗口（交易日历/相关性/候选池有效性统计）…")
    prep = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=start_ts,
        end_cut=end_ts,
        frequency=str(frequency),
        rebalance_timing=str(rebalance_timing),
        corr_lookback=int(corr_lookback),
        smooth_window=int(smooth_window),
        str_lookback_days=int(str_lookback_days),
        str_shrink_k=float(str_shrink_k),
        str_min_trades=int(str_min_trades_tstat),
        elig_min_trades=int(elig_min_trades),
        calendar_mode=str(calendar_mode or "union"),
        calendar_code=str(calendar_code or "000300"),
    )

    _log("构造候选池：balanced(weak filter effectiveness_rank)…")
    cand_bal = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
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
    eligible_bal = _merge_eligibility(base=prep.eligible_by_decision, extra=cand_bal, min_needed=int(pool_size))

    _log("构造候选池：attack(hard filter double-effective)…")
    cand_attack = ors.build_effectiveness_topk_eligibility_by_rebalance(
        indicators=prep.indicators,
        strat_feats_by_rebalance=prep.strat_feats_by_decision,
        universe=prep.universe,
        topk=int(cand_topk),
        min_trades=int(cand_min_trades),
        min_expect=float(min_expect),
        min_tstat=float(min_tstat),
        max_stale_days=int(cand_max_stale),
        min_close_obs=int(cand_min_close_obs),
    )
    eligible_attack = _merge_eligibility(base=prep.eligible_by_decision, extra=cand_attack, min_needed=int(pool_size))

    _log("构造候选池：defense(weak filter effectiveness_rank)…")
    # defense: reuse rank method; allow its own candidate_pool overrides if provided
    cp_def = sel_def.get("candidate_pool", {}) if isinstance(sel_def.get("candidate_pool", {}), dict) else {}
    def_topk = int(cp_def.get("pool_size", cand_topk))
    def_min_trades = int(cp_def.get("min_trades", cand_min_trades))
    def_max_stale = int(cp_def.get("max_stale_days", cand_max_stale))
    def_min_close_obs = int(cp_def.get("min_close_obs", cand_min_close_obs))
    def_eff_w = cp_def.get("effectiveness_rank_weights", {}) if isinstance(cp_def.get("effectiveness_rank_weights", {}), dict) else eff_w
    def_w_mean = float(def_eff_w.get("str_mean", cand_w_mean))
    def_w_tstat = float(def_eff_w.get("str_tstat", cand_w_tstat))
    def_w_win = float(def_eff_w.get("str_win", cand_w_win))
    def_w_n = float(def_eff_w.get("str_n", cand_w_n))

    cand_def = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
        indicators=prep.indicators,
        strat_feats_by_rebalance=prep.strat_feats_by_decision,
        universe=prep.universe,
        topk=int(def_topk),
        min_trades=int(def_min_trades),
        w_mean=float(def_w_mean),
        w_tstat=float(def_w_tstat),
        w_win=float(def_w_win),
        w_n=float(def_w_n),
        max_stale_days=int(def_max_stale),
        min_close_obs=int(def_min_close_obs),
    )
    eligible_def = _merge_eligibility(base=prep.eligible_by_decision, extra=cand_def, min_needed=int(pool_size))

    def _simulate_selection(weights: Dict[str, float], eligible: Dict[pd.Timestamp, set[str]]) -> Tuple[pd.DataFrame, float]:
        _eq_tmp, selection_df, _met_tmp, _executed_tmp, turnover_avg, _by_year = ors.simulate_periodic_pool_mtm(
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
            cash_annual_rate=0.0,
        )
        return selection_df, float(turnover_avg)

    _log("运行选池：attack…")
    sel_attack_df, turnover_attack = _simulate_selection(weights_attack, eligible_attack)
    _log("运行选池：balanced…")
    sel_bal_df, turnover_bal = _simulate_selection(weights_bal, eligible_bal)
    _log("运行选池：defense…")
    sel_def_df, turnover_def = _simulate_selection(weights_def, eligible_def)

    _log("构造 targets_by_date…")
    targets_attack = _build_targets_by_date(trading_dates=prep.calendar, selection_df=sel_attack_df, pool_size=int(pool_size))
    targets_bal = _build_targets_by_date(trading_dates=prep.calendar, selection_df=sel_bal_df, pool_size=int(pool_size))
    targets_def = _build_targets_by_date(trading_dates=prep.calendar, selection_df=sel_def_df, pool_size=int(pool_size))

    _log("加载周线 gate（000905）与日线 gate（000852）…")
    weekly_series = _load_weekly_gate_series(weekly_000905_path)
    daily_series = _load_daily_trend_adx_series(processed_dir, code=str(daily_gate_code))
    regime_by_date, weekly_gate_df = _build_weekly_three_state_regime_by_date(
        trading_dates=prep.calendar,
        weekly_000905=weekly_series,
        weekly_adx_th=float(weekly_adx_th),
        daily_gate=daily_series,
        daily_adx_th=float(daily_adx_th),
        daily_adx_up_days=int(daily_adx_up_days),
    )

    _log("合成 per-day targets（三态 soft 切换）…")
    combined_targets: Dict[pd.Timestamp, List[str]] = {}
    for d in pd.to_datetime(prep.calendar):
        st = str(regime_by_date.get(pd.to_datetime(d), "balanced"))
        if st == "defense":
            combined_targets[pd.to_datetime(d)] = list(targets_def[pd.to_datetime(d)])
        elif st == "attack":
            combined_targets[pd.to_datetime(d)] = list(targets_attack[pd.to_datetime(d)])
        else:
            combined_targets[pd.to_datetime(d)] = list(targets_bal[pd.to_datetime(d)])

    _log("组合层回测：月度等权再平衡（soft 切换）…")
    forced_end_keys = _detect_forced_end_close_keys(
        indicators=prep.indicators, calendar=prep.calendar, trade_lookup_idx=prep.trade_lookup_idx
    )
    eq_series, pos_df, reb_df, stats, trades_df = _simulate_monthly_eqw_rebalance(
        trading_dates=prep.calendar,
        targets_by_date=combined_targets,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        cash_annual_rate=float(cash_annual_rate),
        single_side_fee=float(single_side_fee),
        force_close_end_keys=set(),
        monthly_rebalance=True,
        code_to_name=code_to_name,
    )
    eq_series_live, pos_live, reb_live, stats_live, trades_live = _simulate_monthly_eqw_rebalance(
        trading_dates=prep.calendar,
        targets_by_date=combined_targets,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        cash_annual_rate=float(cash_annual_rate),
        single_side_fee=float(single_side_fee),
        force_close_end_keys=set(forced_end_keys),
        monthly_rebalance=True,
        code_to_name=code_to_name,
    )

    metrics = ors.compute_mtm_metrics(eq_series)
    metrics_live = ors.compute_mtm_metrics(eq_series_live)
    executed = int(stats.get("signal_opens", 0))

    created_at = datetime.now().isoformat(timespec="seconds")
    rid = run_id or _now_ts()
    run_dir = Path(runs_root) / str(strategy_id) / str(rid)
    ensure_dir(run_dir)

    def _equity_frame(s: pd.Series) -> pd.DataFrame:
        ss = pd.to_numeric(s, errors="coerce").dropna().astype(float)
        if ss.empty:
            return pd.DataFrame(columns=["date", "equity", "drawdown"])
        dd = ss / ss.cummax() - 1.0
        return pd.DataFrame({"date": ss.index.date.astype(str), "equity": ss.values, "drawdown": dd.values})

    eq_out = _equity_frame(eq_series)
    eq_live_out = _equity_frame(eq_series_live)

    # weekly selection table for UI
    sel_rows: List[Dict[str, Any]] = []

    def _join_codes(codes: List[str]) -> str:
        return ",".join([str(c).strip() for c in codes if str(c).strip()])

    def _with_names(codes: List[str]) -> str:
        pairs = [f"{c}:{code_to_name.get(str(c),'')}" for c in codes if str(c).strip()]
        return ",".join(pairs)

    # build weekly rows using weekly_gate_df (week_start as effective date)
    for _, r in weekly_gate_df.iterrows():
        ws = str(r.get("week_start", "")).strip()
        if not ws:
            continue
        try:
            week_start = pd.to_datetime(ws)
        except Exception:
            continue
        if week_start not in combined_targets:
            continue
        st = str(r.get("state", "")).strip() or "balanced"
        codes = combined_targets.get(week_start, [""] * int(pool_size))
        codes = [str(c) for c in (codes or [])]
        core = codes[: int(core_slots)]
        sat = codes[int(core_slots) : int(pool_size)]
        sel_rows.append(
            {
                "date": week_start.date().isoformat(),
                "decision_date": str(r.get("decision_label", "")).strip(),
                "state": st,
                "core": _join_codes(core),
                "satellite": _join_codes(sat),
                "selected": _join_codes(codes),
                "core_named": _with_names(core),
                "satellite_named": _with_names(sat),
                "selected_named": _with_names(codes),
                "week_end": str(r.get("week_end", "")).strip(),
                "weekly_date_used": str(r.get("weekly_date_used", "")).strip(),
                "weekly_adx": r.get("weekly_adx", np.nan),
                "BASICTREND_DOWN_SHORT": r.get("BASICTREND_DOWN_SHORT", 0),
                "daily_date_used": str(r.get("daily_date_used", "")).strip(),
                "daily_basictre": r.get("daily_basictre", np.nan),
                "daily_adx": r.get("daily_adx", np.nan),
                "daily_adx_up": r.get("daily_adx_up", 0),
            }
        )

    sel_out = pd.DataFrame(sel_rows)
    if not sel_out.empty:
        sel_out = sel_out.sort_values(["date"]).reset_index(drop=True)

    # aggregate positions
    pos_agg = (
        pos_df.groupby(["date", "holding_code", "holding_name"], as_index=False)
        .agg({"weight": "sum", "value": "sum"})
        .sort_values(["date", "weight"], ascending=[True, False])
        .reset_index(drop=True)
    )
    pos_agg_live = (
        pos_live.groupby(["date", "holding_code", "holding_name"], as_index=False)
        .agg({"weight": "sum", "value": "sum"})
        .sort_values(["date", "weight"], ascending=[True, False])
        .reset_index(drop=True)
    )

    # sort trades
    trades_df = trades_df.sort_values(["buy_date", "slot", "code"]).reset_index(drop=True)
    trades_live = trades_live.sort_values(["buy_date", "slot", "code"]).reset_index(drop=True)

    state_counts = {str(k): int(v) for k, v in weekly_gate_df["state"].value_counts().to_dict().items()} if not weekly_gate_df.empty else {}

    summary = {
        "metrics": {k: float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float, np.number))},
        "metrics_live": {k: float(v) for k, v in (metrics_live or {}).items() if isinstance(v, (int, float, np.number))},
        "executed_trades": int(executed),
        "portfolio": {
            "monthly_eqw_rebalance": True,
            "single_side_fee": float(single_side_fee),
            "cash_annual_rate": float(cash_annual_rate),
            "rebalance_stats": {k: float(v) for k, v in (stats or {}).items() if isinstance(v, (int, float, np.number))},
            "rebalance_stats_live": {
                k: float(v) for k, v in (stats_live or {}).items() if isinstance(v, (int, float, np.number))
            },
            "forced_end_trade_keys": int(len(forced_end_keys)),
        },
        "three_state_switch": {
            "mode": "soft",
            "attack_params_path": os.path.relpath(str(attack_params_path), str(REPO_ROOT)),
            "balanced_params_path": os.path.relpath(str(balanced_params_path), str(REPO_ROOT)),
            "defense_params_path": os.path.relpath(str(defense_params_path), str(REPO_ROOT)),
            "weekly_000905_path": os.path.relpath(str(weekly_000905_path), str(REPO_ROOT)),
            "daily_gate_code": str(daily_gate_code),
            "weekly_adx_th": float(weekly_adx_th),
            "daily_adx_th": float(daily_adx_th),
            "daily_adx_up_days": int(daily_adx_up_days),
            "attack_pool_rule": {
                "method": "double_effective_hard_filter",
                "topk": int(cand_topk),
                "min_trades": int(cand_min_trades),
                "min_expect": float(min_expect),
                "min_tstat": float(min_tstat),
                "corr_threshold": float(corr_threshold),
            },
            "state_counts": state_counts,
            "turnover_attack": float(turnover_attack),
            "turnover_balanced": float(turnover_bal),
            "turnover_defense": float(turnover_def),
        },
        "inputs": {
            "frequency": str(frequency),
            "rebalance_timing": str(rebalance_timing),
            "pool_size": int(pool_size),
            "core_slots": int(core_slots),
            "corr_threshold": float(corr_threshold),
            "corr_lookback": int(corr_lookback),
            "buffer": int(buffer_base),
            "score_keep_delta": float(score_keep_delta),
            "min_hold_rebalances": int(min_hold_rebalances),
            "cash_annual_rate": float(cash_annual_rate),
            "single_side_fee": float(single_side_fee),
        },
        "counts": {
            "calendar_days": int(len(prep.calendar)),
            "positions_rows": int(len(pos_df)),
            "trades_rows": int(len(trades_df)),
            "selection_rows": int(len(sel_out)),
            "weekly_gate_rows": int(len(weekly_gate_df)),
        },
    }

    meta = {
        "run_id": str(rid),
        "strategy_id": str(strategy_id),
        "created_at": str(created_at),
        "start": str(start_ts.date()),
        "end": str(end_ts.date()),
        "calendar_mode": str(calendar_mode or "union"),
        "calendar_code": str(calendar_code or "000300"),
        "attack_params_path": os.path.relpath(str(attack_params_path), str(REPO_ROOT)),
        "balanced_params_path": os.path.relpath(str(balanced_params_path), str(REPO_ROOT)),
        "defense_params_path": os.path.relpath(str(defense_params_path), str(REPO_ROOT)),
        "weekly_000905_path": os.path.relpath(str(weekly_000905_path), str(REPO_ROOT)),
        "trades_path": os.path.relpath(str(trades_path), str(REPO_ROOT)),
        "processed_dir": os.path.relpath(str(processed_dir), str(REPO_ROOT)),
        "daily_gate_code": str(daily_gate_code),
        "cash_annual_rate": float(cash_annual_rate),
        "fee_assumption": fee_assumption,
        "portfolio_rebalance": "monthly_eqw",
    }

    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    eq_out.to_csv(run_dir / "equity.csv", index=False)
    eq_live_out.to_csv(run_dir / "equity_live.csv", index=False)
    sel_out.to_csv(run_dir / "selection.csv", index=False)
    weekly_gate_df.to_csv(run_dir / "weekly_gate.csv", index=False)
    sel_attack_df.to_csv(run_dir / "selection_attack.csv", index=False)
    sel_bal_df.to_csv(run_dir / "selection_balanced.csv", index=False)
    sel_def_df.to_csv(run_dir / "selection_defense.csv", index=False)
    pos_df.to_csv(run_dir / "positions_daily.csv", index=False)
    pos_agg.to_csv(run_dir / "positions_daily_agg.csv", index=False)
    pos_live.to_csv(run_dir / "positions_daily_live.csv", index=False)
    pos_agg_live.to_csv(run_dir / "positions_daily_agg_live.csv", index=False)
    trades_df.to_csv(run_dir / "trades_executed.csv", index=False)
    trades_live.to_csv(run_dir / "trades_executed_live.csv", index=False)
    reb_df.to_csv(run_dir / "rebalance_events.csv", index=False)
    reb_live.to_csv(run_dir / "rebalance_events_live.csv", index=False)

    # compact excel report for filehelper share
    try:
        report_path = run_dir / "report.xlsx"
        with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
            pd.DataFrame([meta]).to_excel(writer, sheet_name="meta", index=False)
            pd.json_normalize(summary).to_excel(writer, sheet_name="summary", index=False)
            eq_out.to_excel(writer, sheet_name="equity", index=False)
            eq_live_out.to_excel(writer, sheet_name="equity_live", index=False)
            weekly_gate_df.to_excel(writer, sheet_name="weekly_gate", index=False)
            sel_out.to_excel(writer, sheet_name="selection_weekly", index=False)
            trades_df.to_excel(writer, sheet_name="trades", index=False)
            trades_live.to_excel(writer, sheet_name="trades_live", index=False)
            pos_agg.tail(5000).to_excel(writer, sheet_name="pos_agg_tail", index=False)
    except Exception:
        pass

    _log(f"Done: {run_dir}")
    return run_dir


def export_run_artifacts(
    *,
    base_params_path: Path | str,
    trades_path: Path | str,
    processed_dir: Path | str,
    start: str,
    end: str,
    cash_annual_rate: float = 0.015,
    runs_root: Path | str = DEFAULT_RUNS_ROOT,
    strategy_id: str = "u192_monthly_attack",
    calendar_mode: str = "union",
    calendar_code: str = "000300",
    run_id: Optional[str] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    生成一套策略运行产物，并返回 run_dir。
    """

    def _log(msg: str) -> None:
        if log is not None:
            try:
                log(msg)
            except Exception:
                pass

    base_params_path = Path(base_params_path)
    trades_path = Path(trades_path)
    processed_dir = Path(processed_dir)
    runs_root = Path(runs_root)

    if not base_params_path.exists():
        raise FileNotFoundError(f"base_params 不存在: {base_params_path}")
    if not trades_path.exists():
        raise FileNotFoundError(f"trades 不存在: {trades_path}")
    if not processed_dir.exists():
        raise FileNotFoundError(f"processed_dir 不存在: {processed_dir}")

    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)
    if start_ts >= end_ts:
        raise ValueError("start 必须 < end")

    base = json.loads(base_params_path.read_text(encoding="utf-8"))
    sel = base.get("selection") or {}

    frequency = str(base.get("frequency") or "monthly")
    rebalance_timing = str(base.get("rebalance_timing") or "period_end")
    pool_size = int(base.get("pool_size", 4))

    weights = ors.normalize_weights({str(k): float(v) for k, v in (sel.get("weights") or {}).items()})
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

    fee_assumption = str(base.get("fee_assumption") or "")
    single_side_fee = _parse_fee_assumption_single_side_fee(fee_assumption, default=0.0001)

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

    _log("加载交易明细与指数名称映射…")
    universe, code_to_name = _load_universe_and_names(str(trades_path))
    trades_all_global = ors.load_trades(str(trades_path), universe=universe)
    if not trades_all_global:
        raise RuntimeError("交易明细为空，无法回测")

    _log("加载指标数据…")
    indicators = ors.load_indicators(str(processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source=str(poshold_source),
        position_hold_threshold=float(position_hold_threshold),
    )

    _log("准备窗口（交易日历/相关性/候选池有效性统计）…")
    prep = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=start_ts,
        end_cut=end_ts,
        frequency=str(frequency),
        rebalance_timing=str(rebalance_timing),
        corr_lookback=int(corr_lookback),
        smooth_window=int(smooth_window),
        str_lookback_days=int(str_lookback_days),
        str_shrink_k=float(str_shrink_k),
        str_min_trades=int(str_min_trades_tstat),
        elig_min_trades=int(elig_min_trades),
        calendar_mode=str(calendar_mode or "union"),
        calendar_code=str(calendar_code or "000300"),
    )

    _log("构造 TopK 候选池（effectiveness_rank）并合并 eligibility…")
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

    _log("运行回测（生成 selection / 锁仓换池逻辑）…")
    _eq_tmp, selection_df, _met_tmp, executed_tmp, turnover_avg, trades_by_year = ors.simulate_periodic_pool_mtm(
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
        cash_annual_rate=0.0,
    )

    _log("组合层回测：月度等权再平衡（修正权重漂移）…")
    targets_by_date = _build_targets_by_date(trading_dates=prep.calendar, selection_df=selection_df, pool_size=int(pool_size))
    forced_end_keys = _detect_forced_end_close_keys(
        indicators=prep.indicators, calendar=prep.calendar, trade_lookup_idx=prep.trade_lookup_idx
    )

    eq_series, pos_df, reb_df, stats, trades_df = _simulate_monthly_eqw_rebalance(
        trading_dates=prep.calendar,
        targets_by_date=targets_by_date,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        cash_annual_rate=float(cash_annual_rate),
        single_side_fee=float(single_side_fee),
        force_close_end_keys=set(),  # 回测口径：按 trades 的 end 强平
        monthly_rebalance=True,
        code_to_name=code_to_name,
    )
    eq_series_live, pos_live, reb_live, stats_live, trades_live = _simulate_monthly_eqw_rebalance(
        trading_dates=prep.calendar,
        targets_by_date=targets_by_date,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        cash_annual_rate=float(cash_annual_rate),
        single_side_fee=float(single_side_fee),
        force_close_end_keys=set(forced_end_keys),  # 贴近实盘：忽略样本末端强平
        monthly_rebalance=True,
        code_to_name=code_to_name,
    )

    # metrics from rebalanced equity
    metrics = ors.compute_mtm_metrics(eq_series)
    metrics_live = ors.compute_mtm_metrics(eq_series_live)
    executed = int(stats.get("signal_opens", executed_tmp))

    # -------- artifacts --------
    created_at = datetime.now().isoformat(timespec="seconds")
    rid = run_id or _now_ts()
    run_dir = Path(runs_root) / str(strategy_id) / str(rid)
    ensure_dir(run_dir)

    def _equity_frame(s: pd.Series) -> pd.DataFrame:
        ss = pd.to_numeric(s, errors="coerce").dropna().astype(float)
        if ss.empty:
            return pd.DataFrame(columns=["date", "equity", "drawdown"])
        dd = ss / ss.cummax() - 1.0
        return pd.DataFrame({"date": ss.index.date.astype(str), "equity": ss.values, "drawdown": dd.values})

    eq_out = _equity_frame(eq_series)
    eq_live_out = _equity_frame(eq_series_live)

    # selection (add names)
    sel_out = selection_df.copy()
    if not sel_out.empty:
        for c in ("date", "decision_date"):
            if c in sel_out.columns:
                sel_out[c] = pd.to_datetime(sel_out[c]).dt.date.astype(str)

        def _with_names(s: str) -> str:
            codes = [c.strip() for c in str(s).split(",") if c.strip()]
            pairs = [f"{c}:{code_to_name.get(c,'')}" for c in codes]
            return ",".join(pairs)

        if "selected" in sel_out.columns:
            sel_out["selected_named"] = sel_out["selected"].map(_with_names)
        if "core" in sel_out.columns:
            sel_out["core_named"] = sel_out["core"].map(_with_names)
        if "satellite" in sel_out.columns:
            sel_out["satellite_named"] = sel_out["satellite"].map(_with_names)

    # positions (agg)
    if not pos_df.empty:
        pos_df = pos_df.sort_values(["date", "slot"]).reset_index(drop=True)
    if not pos_live.empty:
        pos_live = pos_live.sort_values(["date", "slot"]).reset_index(drop=True)

    pos_agg = pd.DataFrame(columns=["date", "holding_code", "holding_name", "weight", "value"])
    if not pos_df.empty:
        pos_agg = (
            pos_df.groupby(["date", "holding_code", "holding_name"], as_index=False)[["weight", "value"]]
            .sum()
            .sort_values(["date", "weight"], ascending=[True, False])
        )

    pos_agg_live = pd.DataFrame(columns=["date", "holding_code", "holding_name", "weight", "value"])
    if not pos_live.empty:
        pos_agg_live = (
            pos_live.groupby(["date", "holding_code", "holding_name"], as_index=False)[["weight", "value"]]
            .sum()
            .sort_values(["date", "weight"], ascending=[True, False])
        )
    if not trades_df.empty:
        trades_df = trades_df.sort_values(["buy_date", "slot", "code"]).reset_index(drop=True)
    if not trades_live.empty:
        trades_live = trades_live.sort_values(["buy_date", "slot", "code"]).reset_index(drop=True)

    tby = trades_by_year if isinstance(trades_by_year, pd.Series) else pd.Series(dtype=int)
    summary = {
        "metrics": {k: float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float, np.number))},
        "metrics_live": {k: float(v) for k, v in (metrics_live or {}).items() if isinstance(v, (int, float, np.number))},
        "executed_trades": int(executed),
        "turnover_per_rebalance_avg": float(turnover_avg),
        "trades_by_year": {str(int(k)): int(v) for k, v in tby.to_dict().items()},
        "portfolio": {
            "monthly_eqw_rebalance": True,
            "single_side_fee": float(single_side_fee),
            "cash_annual_rate": float(cash_annual_rate),
            "rebalance_stats": {k: float(v) for k, v in (stats or {}).items() if isinstance(v, (int, float, np.number))},
            "rebalance_stats_live": {
                k: float(v) for k, v in (stats_live or {}).items() if isinstance(v, (int, float, np.number))
            },
            "forced_end_trade_keys": int(len(forced_end_keys)),
        },
        "inputs": {
            "frequency": str(frequency),
            "rebalance_timing": str(rebalance_timing),
            "pool_size": int(pool_size),
            "core_slots": int(core_slots),
            "corr_threshold": float(corr_threshold),
            "corr_lookback": int(corr_lookback),
            "buffer": int(buffer_base),
            "score_keep_delta": float(score_keep_delta),
            "min_hold_rebalances": int(min_hold_rebalances),
            "cash_annual_rate": float(cash_annual_rate),
            "single_side_fee": float(single_side_fee),
        },
        "counts": {
            "calendar_days": int(len(prep.calendar)),
            "positions_rows": int(len(pos_df)),
            "trades_rows": int(len(trades_df)),
            "selection_rows": int(len(sel_out)),
        },
    }

    meta = {
        "run_id": str(rid),
        "strategy_id": str(strategy_id),
        "created_at": str(created_at),
        "start": str(start_ts.date()),
        "end": str(end_ts.date()),
        "calendar_mode": str(calendar_mode or "union"),
        "calendar_code": str(calendar_code or "000300"),
        "base_params_path": os.path.relpath(str(base_params_path), str(REPO_ROOT)),
        "trades_path": os.path.relpath(str(trades_path), str(REPO_ROOT)),
        "processed_dir": os.path.relpath(str(processed_dir), str(REPO_ROOT)),
        "cash_annual_rate": float(cash_annual_rate),
        "fee_assumption": fee_assumption,
        "portfolio_rebalance": "monthly_eqw",
    }

    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    eq_out.to_csv(run_dir / "equity.csv", index=False)
    eq_live_out.to_csv(run_dir / "equity_live.csv", index=False)
    sel_out.to_csv(run_dir / "selection.csv", index=False)
    pos_df.to_csv(run_dir / "positions_daily.csv", index=False)
    pos_agg.to_csv(run_dir / "positions_daily_agg.csv", index=False)
    pos_live.to_csv(run_dir / "positions_daily_live.csv", index=False)
    pos_agg_live.to_csv(run_dir / "positions_daily_agg_live.csv", index=False)
    trades_df.to_csv(run_dir / "trades_executed.csv", index=False)
    trades_live.to_csv(run_dir / "trades_executed_live.csv", index=False)
    reb_df.to_csv(run_dir / "rebalance_events.csv", index=False)
    reb_live.to_csv(run_dir / "rebalance_events_live.csv", index=False)

    _log(f"Done: {run_dir}")
    return run_dir
