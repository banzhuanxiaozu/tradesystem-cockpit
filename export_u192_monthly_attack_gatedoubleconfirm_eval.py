"""
双确认门控（A3）：risk_off 用宽基指数覆盖，risk_on 用“相对强弱比值(A/B)”确认。

目的：
- 在不牺牲 VAL 稳健性的前提下，进一步提升 TEST（或至少减少 trades/turnover）
- 避免 A2 里“loose 比值门控”在某些月份误开 w_short（用 risk_off 宽基做保险丝）

门控结构（沿用当前最优框架）：
- Top50 候选池：long=3y rolling str_* effectiveness_rank，short=12m rolling str_* effectiveness_rank
- 宏观：趋势流动性比例 vs KAMA -> macro_state（risk_on/neutral/risk_off）
- risk_off 指数门控（默认 000300）：
  - idx_regime: close > MA120 & mom20>0 => risk_on；close < MA120 & mom20<0 => risk_off；否则 transition
- ratio 门控：ratio=A_close/B_close 用同样逻辑得 ratio_regime
- gate_state（双确认）：
  - 若 idx_regime == risk_off => gate_state=risk_off
  - 否则若 macro_state==risk_on 且 ratio_regime 满足确认条件 => gate_state=risk_on
  - 否则 => neutral
  - confirm_mode:
    - strict: ratio_regime == risk_on
    - loose:  ratio_regime != risk_off（risk_on 或 transition）
- w_short：gate_state=risk_on 时 w_on（默认0.30），其它为0；w_long=1-w_short

输出：Excel（train/val/test summary + gate_state 分布）
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import analyze_trend_liquidity_ratio_integration as tl
import optimize_rotation_score as ors
import walk_forward_overfit_check as wf
from sweep_u192_monthly_regime_gate import _index_regime, _load_universe_and_names, _merge_eligibility


def _parse_range(s: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    parts = str(s).split("..")
    if len(parts) != 2:
        raise ValueError(f"windows 格式应为 'YYYY-MM-DD..YYYY-MM-DD'，但收到: {s}")
    return pd.to_datetime(parts[0]), pd.to_datetime(parts[1])


def _asof_align_obj(series: pd.Series, dates: List[pd.Timestamp], default: str = "neutral") -> pd.Series:
    if series is None or series.empty:
        return pd.Series([default] * len(dates), index=pd.to_datetime(dates), dtype=object)
    s = series.sort_index()
    idx = s.index.values
    vals = s.values
    dt = pd.to_datetime(pd.Index(dates)).values.astype("datetime64[ns]")
    pos = np.searchsorted(idx, dt, side="right") - 1
    out = np.full(len(dt), default, dtype=object)
    ok = pos >= 0
    out[ok] = vals[pos[ok]]
    return pd.Series(out, index=pd.to_datetime(dates), dtype=object)


def _infer_name_from_processed(processed_dir: str, code: str) -> str:
    code = str(code)
    pat = re.compile(rf"^{re.escape(code)}-(.+?)_indicators\\.csv$")
    p = Path(processed_dir)
    if not p.exists():
        return ""
    for f in p.iterdir():
        m = pat.match(f.name)
        if m:
            return str(m.group(1))
    return ""


def _regime_to_macro_state(regime: str) -> str:
    r = str(regime).strip().lower()
    if r in {"spring", "summer"}:
        return "risk_on"
    if r in {"autumn", "winter"}:
        return "risk_off"
    return "neutral"


def _ratio_regime_series(
    *,
    indicators: Dict[str, pd.DataFrame],
    a: str,
    b: str,
) -> pd.Series:
    a = str(a)
    b = str(b)
    if a not in indicators or b not in indicators:
        return pd.Series(dtype=object)
    da = indicators[a]
    db = indicators[b]
    if da.empty or db.empty or "close" not in da.columns or "close" not in db.columns:
        return pd.Series(dtype=object)

    ca = pd.to_numeric(da["close"], errors="coerce")
    cb = pd.to_numeric(db["close"], errors="coerce")
    idx = pd.to_datetime(pd.Index(ca.index).union(pd.Index(cb.index))).sort_values()
    ca2 = ca.reindex(idx).ffill()
    cb2 = cb.reindex(idx).ffill()
    ratio = (ca2 / cb2).replace([np.inf, -np.inf], np.nan)

    ma120 = ratio.rolling(120, min_periods=60).mean()
    mom20 = ratio.pct_change(20)

    reg = pd.Series("transition", index=idx, dtype=object)
    m_on = ratio.notna() & ma120.notna() & mom20.notna() & (ratio > ma120) & (mom20 > 0)
    m_off = ratio.notna() & ma120.notna() & mom20.notna() & (ratio < ma120) & (mom20 < 0)
    reg.loc[m_on] = "risk_on"
    reg.loc[m_off] = "risk_off"
    return reg.dropna()


def _gate_state(
    *,
    idx_regime: str,
    macro_state: str,
    ratio_regime: str,
    confirm_mode: str,
) -> str:
    idx_r = str(idx_regime).strip().lower()
    ms = str(macro_state).strip().lower()
    rr = str(ratio_regime).strip().lower()
    cm = str(confirm_mode).strip().lower()

    if idx_r == "risk_off":
        return "risk_off"

    if ms != "risk_on":
        return "neutral"

    if cm == "strict":
        return "risk_on" if rr == "risk_on" else "neutral"
    if cm == "loose":
        return "risk_on" if rr != "risk_off" else "neutral"
    raise ValueError(f"unsupported confirm_mode: {confirm_mode}")


def _make_w_maps(
    *,
    decision_dates: List[pd.Timestamp],
    idx_regime_by_decision: pd.Series,
    macro_state_by_decision: pd.Series,
    ratio_regime_by_decision: pd.Series,
    confirm_mode: str,
    w_on: float,
) -> Tuple[Dict[pd.Timestamp, float], Dict[pd.Timestamp, float], pd.Series]:
    idx = pd.to_datetime(pd.Index(decision_dates))
    idx_r = idx_regime_by_decision.reindex(idx).astype(str)
    ms = macro_state_by_decision.reindex(idx).astype(str)
    rr = ratio_regime_by_decision.reindex(idx).astype(str)

    gate = pd.Series(
        [
            _gate_state(idx_regime=i, macro_state=m, ratio_regime=r, confirm_mode=confirm_mode)
            for i, m, r in zip(idx_r.values, ms.values, rr.values)
        ],
        index=idx,
        dtype=object,
    )
    w_short = {pd.to_datetime(d): (float(w_on) if str(gate.loc[pd.to_datetime(d)]) == "risk_on" else 0.0) for d in idx}
    w_short = {d: float(np.clip(v, 0.0, 1.0)) for d, v in w_short.items()}
    w_long = {d: float(1.0 - float(v)) for d, v in w_short.items()}
    return w_short, w_long, gate


def _simulate(
    *,
    prep: wf.WindowPrep,
    weights: Dict[str, float],
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    score_keep_delta: float,
    min_hold_rebalances: int,
    eligible_by_decision: Dict[pd.Timestamp, set[str]],
) -> Tuple[Dict[str, float], int, float, int]:
    _, _, met, executed, turnover, trades_by_year = ors.simulate_periodic_pool_mtm(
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
    )
    max_trades_per_year = (
        int(pd.to_numeric(trades_by_year, errors="coerce").max())
        if trades_by_year is not None and not trades_by_year.empty
        else 0
    )
    return met, int(executed), float(turnover), int(max_trades_per_year)


def main() -> int:
    p = argparse.ArgumentParser(description="A3: double confirm gate (index risk_off + ratio risk_on confirm)")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--trend-liquidity", default="总量策略/data/market_indicators/trend_liquidity_ratio_latest.pkl")
    p.add_argument("--trend-liquidity-kama", default="总量策略/data/market_indicators/trend_liquidity_ratio_kama_latest.pkl")
    p.add_argument("--kama-low-z", type=float, default=-0.8)
    p.add_argument("--kama-high-z", type=float, default=0.8)
    p.add_argument("--kama-slope-days", type=int, default=20)
    p.add_argument("--risk-off-index", default="000300")
    p.add_argument("--ratio-pairs", default="000852/000300,399006/399001,399006/000852,399006/000905,000852/000905")
    p.add_argument("--confirm-modes", default="strict,loose")
    p.add_argument("--w-on", type=float, default=0.30)
    p.add_argument("--out", default="")
    args = p.parse_args()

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
    str_lookback_days_long = int(strat.get("str_lookback_days", 1095))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades_tstat = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    cp = sel.get("candidate_pool", {}) if isinstance(sel.get("candidate_pool", {}), dict) else {}
    cand_topk = int(cp.get("pool_size", 50))
    cand_min_trades_long = int(cp.get("min_trades", 10))
    cand_max_stale = int(cp.get("max_stale_days", 10))
    cand_min_close_obs = int(cp.get("min_close_obs", 252))
    eff_w = cp.get("effectiveness_rank_weights", {}) if isinstance(cp.get("effectiveness_rank_weights", {}), dict) else {}
    cand_w_mean = float(eff_w.get("str_mean", 0.4))
    cand_w_tstat = float(eff_w.get("str_tstat", 0.3))
    cand_w_win = float(eff_w.get("str_win", 0.2))
    cand_w_n = float(eff_w.get("str_n", 0.1))

    windows = base.get("windows") or {}
    train_start, train_end = _parse_range(windows.get("train", "2016-01-01..2021-12-31"))
    val_start, val_end = _parse_range(windows.get("val", "2022-01-01..2023-12-31"))
    test_start, test_end = _parse_range(windows.get("test", "2024-01-01..2025-12-31"))

    risk_off_index = ors.normalize_index_code(str(args.risk_off_index))
    if not risk_off_index:
        raise ValueError("risk-off-index 为空")

    pairs_raw = [x.strip() for x in str(args.ratio_pairs).split(",") if x.strip()]
    pairs: List[Tuple[str, str]] = []
    for p0 in pairs_raw:
        if "/" not in p0:
            continue
        a0, b0 = p0.split("/", 1)
        a = ors.normalize_index_code(a0)
        b = ors.normalize_index_code(b0)
        if a and b:
            pairs.append((a, b))
    if not pairs:
        raise ValueError("未解析到 ratio pairs")

    confirm_modes = [m.strip().lower() for m in str(args.confirm_modes).split(",") if m.strip()]
    if not confirm_modes:
        confirm_modes = ["strict"]

    universe, code_to_name = _load_universe_and_names(str(args.trades))
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    if not trades_all_global:
        raise RuntimeError("未加载到交易记录（trades为空）")

    indicators = ors.load_indicators(str(args.processed_dir), universe)
    needed = sorted(set([risk_off_index] + [c for ab in pairs for c in ab]))
    missing = []
    for c in needed:
        if c in indicators:
            continue
        extra = ors.load_indicators(str(args.processed_dir), [c]).get(c)
        if extra is None or extra.empty:
            missing.append(c)
            continue
        indicators[c] = extra
    if missing:
        print(f"警告：以下指数缺失（相关pair将跳过，或risk_off_index缺失则报错）：{missing}")
        if risk_off_index in set(missing):
            raise RuntimeError(f"risk_off_index({risk_off_index}) 缺失，无法做门控")
        pairs = [(a, b) for (a, b) in pairs if (a not in set(missing) and b not in set(missing))]
    if not pairs:
        raise RuntimeError("所有 pair 都因缺失数据被跳过")

    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source=str(poshold_source),
        position_hold_threshold=float(position_hold_threshold),
    )

    ratio = tl.load_series(str(args.trend_liquidity))
    kama = tl.load_series(str(args.trend_liquidity_kama))
    m_daily, table = tl.build_macro_m_kama_regime(
        ratio=ratio,
        kama=kama,
        low_z=float(args.kama_low_z),
        high_z=float(args.kama_high_z),
        slope_days=int(args.kama_slope_days),
    )

    preps = {
        "train": wf.prepare_window(
            trades_all_global=trades_all_global,
            indicators=indicators,
            universe=universe,
            start_cut=train_start,
            end_cut=train_end,
            frequency="monthly",
            rebalance_timing="period_end",
            corr_lookback=int(corr_lookback),
            smooth_window=int(smooth_window),
            str_lookback_days=int(str_lookback_days_long),
            str_shrink_k=float(str_shrink_k),
            str_min_trades=int(str_min_trades_tstat),
            elig_min_trades=int(elig_min_trades),
        ),
        "val": wf.prepare_window(
            trades_all_global=trades_all_global,
            indicators=indicators,
            universe=universe,
            start_cut=val_start,
            end_cut=val_end,
            frequency="monthly",
            rebalance_timing="period_end",
            corr_lookback=int(corr_lookback),
            smooth_window=int(smooth_window),
            str_lookback_days=int(str_lookback_days_long),
            str_shrink_k=float(str_shrink_k),
            str_min_trades=int(str_min_trades_tstat),
            elig_min_trades=int(elig_min_trades),
        ),
        "test": wf.prepare_window(
            trades_all_global=trades_all_global,
            indicators=indicators,
            universe=universe,
            start_cut=test_start,
            end_cut=test_end,
            frequency="monthly",
            rebalance_timing="period_end",
            corr_lookback=int(corr_lookback),
            smooth_window=int(smooth_window),
            str_lookback_days=int(str_lookback_days_long),
            str_shrink_k=float(str_shrink_k),
            str_min_trades=int(str_min_trades_tstat),
            elig_min_trades=int(elig_min_trades),
        ),
    }

    if not str(args.out).strip():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.out = f"归档_20260106_稳健版/xlsx/eval_u192_gateDoubleConfirmA3_{ts}.xlsx"

    rows = []

    # baseline long-only
    for win_name, prep in preps.items():
        cand_base = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            strat_feats_by_rebalance=prep.strat_feats_by_decision,
            universe=prep.universe,
            topk=int(cand_topk),
            min_trades=int(cand_min_trades_long),
            w_mean=float(cand_w_mean),
            w_tstat=float(cand_w_tstat),
            w_win=float(cand_w_win),
            w_n=float(cand_w_n),
            max_stale_days=int(cand_max_stale),
            min_close_obs=int(cand_min_close_obs),
        )
        elig_base = _merge_eligibility(base=prep.eligible_by_decision, extra=cand_base, min_needed=int(pool_size))
        met, trades_n, turn, max_tr_y = _simulate(
            prep=prep,
            weights=weights,
            pool_size=pool_size,
            core_slots=core_slots,
            corr_with_core=corr_with_core,
            corr_lookback=corr_lookback,
            corr_threshold=corr_threshold,
            buffer=buffer_base,
            score_keep_delta=delta_base,
            min_hold_rebalances=min_hold_base,
            eligible_by_decision=elig_base,
        )
        rows.append(
            {
                "window": win_name,
                "variant": "baseline_long",
                "risk_off_index": risk_off_index,
                "risk_off_index_name": str(code_to_name.get(risk_off_index, "")) or _infer_name_from_processed(str(args.processed_dir), risk_off_index),
                "ratio_pair": "",
                "ratio_pair_name": "",
                "confirm_mode": "",
                "w_on": float(args.w_on),
                "cagr": float(met.get("cagr", np.nan)),
                "max_drawdown": float(met.get("max_drawdown", np.nan)),
                "calmar": float(met.get("calmar", np.nan)),
                "trades": int(trades_n),
                "max_trades_per_year": int(max_tr_y),
                "turnover_per_rebalance": float(turn),
                "gate_risk_on_n": 0,
                "gate_neutral_n": 0,
                "gate_risk_off_n": 0,
            }
        )

    # precompute ratio regimes daily
    ratio_daily: Dict[Tuple[str, str], pd.Series] = {}
    for a, b in pairs:
        ratio_daily[(a, b)] = _ratio_regime_series(indicators=indicators, a=a, b=b)

    for a, b in pairs:
        name_a = str(code_to_name.get(a, "")) or _infer_name_from_processed(str(args.processed_dir), a)
        name_b = str(code_to_name.get(b, "")) or _infer_name_from_processed(str(args.processed_dir), b)
        pair_name = f"{name_a}/{name_b}" if (name_a or name_b) else ""
        reg_daily = ratio_daily.get((a, b), pd.Series(dtype=object))

        for cm in confirm_modes:
            for win_name, prep in preps.items():
                dts = pd.to_datetime(prep.decision_dates)
                macro_regime = _asof_align_obj(table["regime"].astype(str), dts, default="neutral")
                macro_state = macro_regime.map(_regime_to_macro_state).astype(str)
                idx_reg = pd.Series([_index_regime(prep.indicators, d, code=risk_off_index) for d in dts], index=dts, dtype=object)
                ratio_reg = _asof_align_obj(reg_daily.astype(str), dts, default="transition").astype(str)

                w_short, w_long, gate = _make_w_maps(
                    decision_dates=prep.decision_dates,
                    idx_regime_by_decision=idx_reg,
                    macro_state_by_decision=macro_state,
                    ratio_regime_by_decision=ratio_reg,
                    confirm_mode=cm,
                    w_on=float(args.w_on),
                )

                cand = ors.build_effectiveness_rank_mw_topk_eligibility_by_rebalance(
                    indicators=prep.indicators,
                    strat_feats_long_by_rebalance=prep.strat_feats_by_decision,
                    universe=prep.universe,
                    topk=int(cand_topk),
                    min_trades_long=int(cand_min_trades_long),
                    w_mean=float(cand_w_mean),
                    w_tstat=float(cand_w_tstat),
                    w_win=float(cand_w_win),
                    w_n=float(cand_w_n),
                    short_lookback_days=[252],
                    trades_for_short=prep.trades_all,
                    short_shrink_k=float(str_shrink_k),
                    short_min_trades_tstat=int(str_min_trades_tstat),
                    min_trades_short=3,
                    short_agg="mean",
                    w_long_score=1.0,
                    w_short_score=0.0,
                    w_delta_score=0.0,
                    w_long_score_by_rebalance=w_long,
                    w_short_score_by_rebalance=w_short,
                    w_delta_score_by_rebalance=None,
                    max_stale_days=int(cand_max_stale),
                    min_close_obs=int(cand_min_close_obs),
                )

                elig = _merge_eligibility(base=prep.eligible_by_decision, extra=cand, min_needed=int(pool_size))
                met, trades_n, turn, max_tr_y = _simulate(
                    prep=prep,
                    weights=weights,
                    pool_size=pool_size,
                    core_slots=core_slots,
                    corr_with_core=corr_with_core,
                    corr_lookback=corr_lookback,
                    corr_threshold=corr_threshold,
                    buffer=buffer_base,
                    score_keep_delta=delta_base,
                    min_hold_rebalances=min_hold_base,
                    eligible_by_decision=elig,
                )

                vc = gate.value_counts()
                rows.append(
                    {
                        "window": win_name,
                        "variant": f"doubleConfirm_{cm}_short12m_w{float(args.w_on):.2f}",
                        "risk_off_index": risk_off_index,
                        "risk_off_index_name": str(code_to_name.get(risk_off_index, "")) or _infer_name_from_processed(str(args.processed_dir), risk_off_index),
                        "ratio_pair": f"{a}/{b}",
                        "ratio_pair_name": pair_name,
                        "confirm_mode": cm,
                        "w_on": float(args.w_on),
                        "cagr": float(met.get("cagr", np.nan)),
                        "max_drawdown": float(met.get("max_drawdown", np.nan)),
                        "calmar": float(met.get("calmar", np.nan)),
                        "trades": int(trades_n),
                        "max_trades_per_year": int(max_tr_y),
                        "turnover_per_rebalance": float(turn),
                        "gate_risk_on_n": int(vc.get("risk_on", 0)),
                        "gate_neutral_n": int(vc.get("neutral", 0)),
                        "gate_risk_off_n": int(vc.get("risk_off", 0)),
                    }
                )

    summary = pd.DataFrame(rows).sort_values(["window", "calmar"], ascending=[True, False])
    with pd.ExcelWriter(str(args.out), engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="summary", index=False)
    print(f"已输出: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

