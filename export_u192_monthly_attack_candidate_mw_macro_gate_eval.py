"""
评估：U192（月度、period_end）攻势版 baseline Top50（3y rolling effectiveness_rank）
vs “宏观三态门控”多窗口 Top50（3y + short(6M/12M/mean)，动态调 w_short）。

宏观信号：趋势流动性比例（ratio）与其 KAMA（kama）
- 用 build_macro_m_kama_regime 得到 {spring,summer,neutral,autumn,winter}
- 压缩为三态：risk_on(spring/summer), neutral(neutral), risk_off(autumn/winter)
- 根据三态给 w_short（激进/保守两套）

只替换“候选池（Top50）”这一层：
- 交易信号与交易明细不变（POSITION策略生成的 buy/sell）
- 14 因子权重不变（来自 base params）
- 组合构造参数不变（pool_size/core_slots/buffer/min_hold/corr_threshold 等）

输出：Excel（summary + per-window + test窗口明细 + 宏观状态）
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import analyze_trend_liquidity_ratio_integration as tl
import optimize_rotation_score as ors
import walk_forward_overfit_check as wf
from sweep_u192_monthly_regime_gate import _hs300_regime, _load_universe_and_names, _merge_eligibility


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


def _eligibility_to_df(eligible: Dict[pd.Timestamp, set[str]]) -> pd.DataFrame:
    rows = []
    for d in sorted(eligible.keys()):
        codes = sorted([str(c) for c in (eligible.get(d) or set()) if str(c).strip()])
        rows.append({"decision_date": pd.to_datetime(d), "n": int(len(codes)), "candidate_pool": ",".join(codes)})
    return pd.DataFrame(rows)


def _safe_sheet(name: str) -> str:
    name = str(name).strip().replace("/", "_").replace("\\", "_")
    return name[:31] if len(name) > 31 else name


def _regime_to_state(regime: str) -> str:
    r = str(regime).strip().lower()
    if r in {"spring", "summer"}:
        return "risk_on"
    if r in {"autumn", "winter"}:
        return "risk_off"
    return "neutral"


def _make_w_short_by_decision(
    *,
    regimes_by_decision: pd.Series,
    w_short_risk_on: float,
    w_short_neutral: float,
    w_short_risk_off: float,
) -> Dict[pd.Timestamp, float]:
    out: Dict[pd.Timestamp, float] = {}
    for d, reg in regimes_by_decision.items():
        state = _regime_to_state(str(reg))
        if state == "risk_on":
            ws = float(w_short_risk_on)
        elif state == "risk_off":
            ws = float(w_short_risk_off)
        else:
            ws = float(w_short_neutral)
        out[pd.to_datetime(d)] = float(np.clip(ws, 0.0, 1.0))
    return out


def _make_w_short_by_state(
    *,
    state_by_decision: pd.Series,
    w_short_risk_on: float,
    w_short_neutral: float,
    w_short_risk_off: float,
) -> Dict[pd.Timestamp, float]:
    out: Dict[pd.Timestamp, float] = {}
    s = state_by_decision.astype(str)
    for d, st in s.items():
        state = str(st).strip().lower()
        if state == "risk_on":
            ws = float(w_short_risk_on)
        elif state == "risk_off":
            ws = float(w_short_risk_off)
        else:
            ws = float(w_short_neutral)
        out[pd.to_datetime(d)] = float(np.clip(ws, 0.0, 1.0))
    return out


def _make_state_by_decision_hs300_filter(
    *,
    macro_state_by_decision: pd.Series,
    hs300_regime_by_decision: pd.Series,
    mode: str,  # "strict" | "loose" | "hs300_only"
) -> pd.Series:
    mode = str(mode).strip().lower()
    idx = pd.to_datetime(macro_state_by_decision.index)
    out = pd.Series("neutral", index=idx, dtype=object)
    hs = hs300_regime_by_decision.reindex(idx).astype(str)
    ms = macro_state_by_decision.reindex(idx).astype(str)

    # risk_off override
    out.loc[hs == "risk_off"] = "risk_off"

    if mode == "hs300_only":
        out.loc[hs == "risk_on"] = "risk_on"
        out.loc[(hs != "risk_on") & (hs != "risk_off")] = "neutral"
        return out

    if mode == "strict":
        # only enable risk_on when BOTH macro says risk_on AND HS300 confirms risk_on
        out.loc[(ms == "risk_on") & (hs == "risk_on")] = "risk_on"
        out.loc[(ms != "risk_on") & (hs != "risk_off")] = "neutral"
        out.loc[(ms == "risk_on") & (hs != "risk_on") & (hs != "risk_off")] = "neutral"
        return out

    if mode == "loose":
        # enable risk_on when macro says risk_on AND HS300 is not risk_off (risk_on or transition)
        out.loc[(ms == "risk_on") & (hs != "risk_off")] = "risk_on"
        out.loc[(ms != "risk_on") & (hs != "risk_off")] = "neutral"
        return out

    raise ValueError(f"unsupported hs300 filter mode: {mode}")


def _simulate_one(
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
) -> Tuple[pd.Series, pd.DataFrame, Dict[str, float], int, float, int]:
    eq_df, sel, met, executed, turnover, trades_by_year = ors.simulate_periodic_pool_mtm(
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
    equity = eq_df.set_index("date")["equity"].astype(float).sort_index()
    max_trades_per_year = (
        int(pd.to_numeric(trades_by_year, errors="coerce").max())
        if trades_by_year is not None and not trades_by_year.empty
        else 0
    )
    return equity, sel, met, int(executed), float(turnover), int(max_trades_per_year)


def main() -> int:
    p = argparse.ArgumentParser(description="Export U192 monthly attack: macro-gated multi-window candidate Top50")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--trend-liquidity", default="总量策略/data/market_indicators/trend_liquidity_ratio_latest.pkl")
    p.add_argument("--trend-liquidity-kama", default="总量策略/data/market_indicators/trend_liquidity_ratio_kama_latest.pkl")
    p.add_argument("--kama-low-z", type=float, default=-0.8)
    p.add_argument("--kama-high-z", type=float, default=0.8)
    p.add_argument("--kama-slope-days", type=int, default=20)
    p.add_argument("--out", default="", help="输出Excel路径（默认写到归档目录）")
    args = p.parse_args()

    base = json.loads(Path(str(args.base_params)).read_text(encoding="utf-8"))
    sel = base.get("selection") or {}
    weights = sel.get("weights") or {}
    weights = ors.normalize_weights({str(k): float(v) for k, v in weights.items()})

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

    # macro series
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
            str_lookback_days=int(str_lookback_days),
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
            str_lookback_days=int(str_lookback_days),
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
            str_lookback_days=int(str_lookback_days),
            str_shrink_k=float(str_shrink_k),
            str_min_trades=int(str_min_trades_tstat),
            elig_min_trades=int(elig_min_trades),
        ),
    }

    # variants
    weight_sets = [
        {"name": "aggressive", "risk_on": 0.6, "neutral": 0.3, "risk_off": 0.0},
        {"name": "conservative", "risk_on": 0.4, "neutral": 0.2, "risk_off": 0.0},
    ]
    # HS300-confirmed gate (neutral=0 to minimize VAL noise)
    weight_sets_hs = [
        {"name": "aggressiveN0", "risk_on": 0.6, "neutral": 0.0, "risk_off": 0.0},
        {"name": "conservativeN0", "risk_on": 0.4, "neutral": 0.0, "risk_off": 0.0},
        {"name": "midN0", "risk_on": 0.3, "neutral": 0.0, "risk_off": 0.0},
    ]
    short_defs = [
        {"name": "short_6m", "lookbacks": [126], "agg": "mean"},
        {"name": "short_12m", "lookbacks": [252], "agg": "mean"},
        {"name": "short_6m12m_mean", "lookbacks": [126, 252], "agg": "mean"},
    ]

    variants: List[dict] = [{"name": "baseline_long", "kind": "baseline"}]
    for ws in weight_sets:
        for sd in short_defs:
            variants.append(
                {
                    "name": f"macroGate_{ws['name']}_{sd['name']}",
                    "kind": "macro_gate",
                    "w_short": dict(ws),
                    "short": dict(sd),
                }
            )
    for ws in weight_sets_hs:
        for sd in short_defs:
            for mode in ["strict", "loose"]:
                variants.append(
                    {
                        "name": f"macroGateHS300_{mode}_{ws['name']}_{sd['name']}",
                        "kind": "macro_gate_hs300",
                        "hs300_mode": mode,
                        "w_short": dict(ws),
                        "short": dict(sd),
                    }
                )

    if not str(args.out).strip():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.out = f"归档_20260106_稳健版/xlsx/eval_u192_candidatePool_mw_macroGate_{ts}.xlsx"

    rows = []
    eq_test: Dict[str, pd.Series] = {}
    sel_test: Dict[str, pd.DataFrame] = {}
    cand_test: Dict[str, pd.DataFrame] = {}
    macro_test: Dict[str, pd.DataFrame] = {}

    for win_name, prep in preps.items():
        # align macro to decision_dates in this window
        regime_by_decision = _asof_align_obj(table["regime"].astype(str), prep.decision_dates, default="neutral")
        m_by_decision = tl.asof_align(m_daily, prep.decision_dates).astype(float)
        hs300_by_decision = pd.Series(
            [_hs300_regime(prep.indicators, pd.to_datetime(d)) for d in pd.to_datetime(prep.decision_dates)],
            index=pd.to_datetime(prep.decision_dates),
            dtype=object,
        )
        macro_state_by_decision = regime_by_decision.map(_regime_to_state).astype(str)
        macro_base_df = pd.DataFrame(
            {
                "decision_date": pd.to_datetime(prep.decision_dates),
                "macro_regime": regime_by_decision.reindex(pd.to_datetime(prep.decision_dates)).values,
                "macro_state": macro_state_by_decision.reindex(pd.to_datetime(prep.decision_dates)).values,
                "hs300_regime": hs300_by_decision.reindex(pd.to_datetime(prep.decision_dates)).values,
                "macro_m": m_by_decision.reindex(pd.to_datetime(prep.decision_dates)).values,
            }
        )

        for v in variants:
            vname = str(v["name"])
            kind = str(v.get("kind", "baseline"))

            if kind in {"macro_gate", "macro_gate_hs300"}:
                ws = v["w_short"]
                if kind == "macro_gate":
                    w_short_by_decision = _make_w_short_by_decision(
                        regimes_by_decision=regime_by_decision,
                        w_short_risk_on=float(ws["risk_on"]),
                        w_short_neutral=float(ws["neutral"]),
                        w_short_risk_off=float(ws["risk_off"]),
                    )
                else:
                    mode = str(v.get("hs300_mode", "strict"))
                    state_by_decision = _make_state_by_decision_hs300_filter(
                        macro_state_by_decision=macro_state_by_decision,
                        hs300_regime_by_decision=hs300_by_decision,
                        mode=mode,
                    )
                    w_short_by_decision = _make_w_short_by_state(
                        state_by_decision=state_by_decision,
                        w_short_risk_on=float(ws["risk_on"]),
                        w_short_neutral=float(ws["neutral"]),
                        w_short_risk_off=float(ws["risk_off"]),
                    )
                w_long_by_decision = {d: float(1.0 - w) for d, w in w_short_by_decision.items()}

                short = v["short"]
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
                    short_lookback_days=list(short.get("lookbacks") or []),
                    trades_for_short=prep.trades_all,
                    short_shrink_k=float(str_shrink_k),
                    short_min_trades_tstat=int(str_min_trades_tstat),
                    min_trades_short=3,
                    short_agg=str(short.get("agg", "mean")),
                    w_long_score=1.0,
                    w_short_score=0.0,
                    w_delta_score=0.0,
                    w_long_score_by_rebalance=w_long_by_decision,
                    w_short_score_by_rebalance=w_short_by_decision,
                    w_delta_score_by_rebalance=None,
                    max_stale_days=int(cand_max_stale),
                    min_close_obs=int(cand_min_close_obs),
                )
            else:
                cand = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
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

            elig = _merge_eligibility(base=prep.eligible_by_decision, extra=cand, min_needed=int(pool_size))
            equity, sel_df, met, trades_n, turnover, max_trades_y = _simulate_one(
                prep=prep,
                weights=weights,
                pool_size=int(pool_size),
                core_slots=int(core_slots),
                corr_with_core=bool(corr_with_core),
                corr_lookback=int(corr_lookback),
                corr_threshold=float(corr_threshold),
                buffer=int(buffer_base),
                score_keep_delta=float(delta_base),
                min_hold_rebalances=int(min_hold_base),
                eligible_by_decision=elig,
            )

            cand_df = _eligibility_to_df(cand)
            avg_cand_n = float(pd.to_numeric(cand_df["n"], errors="coerce").mean()) if not cand_df.empty else float("nan")
            min_cand_n = int(pd.to_numeric(cand_df["n"], errors="coerce").min()) if not cand_df.empty else 0

            rows.append(
                {
                    "window": str(win_name),
                    "variant": str(vname),
                    "cagr": float(met.get("cagr", np.nan)),
                    "max_drawdown": float(met.get("max_drawdown", np.nan)),
                    "calmar": float(met.get("calmar", np.nan)),
                    "trades": int(trades_n),
                    "max_trades_per_year": int(max_trades_y),
                    "turnover_per_rebalance": float(turnover),
                    "avg_candidate_pool_n": float(avg_cand_n),
                    "min_candidate_pool_n": int(min_cand_n),
                }
            )

            if str(win_name) == "test":
                eq_test[vname] = equity
                sel_df2 = sel_df.copy()
                if "code" in sel_df2.columns:
                    sel_df2["name"] = sel_df2["code"].map(lambda c: str(code_to_name.get(str(c), "")))
                sel_test[vname] = sel_df2
                cand_test[vname] = cand_df

                if kind in {"macro_gate", "macro_gate_hs300"}:
                    ws = v["w_short"]
                    if kind == "macro_gate":
                        state_by_decision = macro_state_by_decision.copy()
                        w_short_by_decision = _make_w_short_by_decision(
                            regimes_by_decision=regime_by_decision,
                            w_short_risk_on=float(ws["risk_on"]),
                            w_short_neutral=float(ws["neutral"]),
                            w_short_risk_off=float(ws["risk_off"]),
                        )
                        hs_mode = ""
                    else:
                        hs_mode = str(v.get("hs300_mode", "strict"))
                        state_by_decision = _make_state_by_decision_hs300_filter(
                            macro_state_by_decision=macro_state_by_decision,
                            hs300_regime_by_decision=hs300_by_decision,
                            mode=hs_mode,
                        )
                        w_short_by_decision = _make_w_short_by_state(
                            state_by_decision=state_by_decision,
                            w_short_risk_on=float(ws["risk_on"]),
                            w_short_neutral=float(ws["neutral"]),
                            w_short_risk_off=float(ws["risk_off"]),
                        )

                    dfm = macro_base_df.copy()
                    dfm["gate_state"] = dfm["decision_date"].map(lambda d: str(state_by_decision.get(pd.to_datetime(d), "")))
                    if hs_mode:
                        dfm["hs300_mode"] = hs_mode
                    dfm["w_short"] = dfm["decision_date"].map(lambda d: float(w_short_by_decision.get(pd.to_datetime(d), np.nan)))
                    dfm["w_long"] = 1.0 - pd.to_numeric(dfm["w_short"], errors="coerce")
                    macro_test[vname] = dfm

    summary = pd.DataFrame(rows).sort_values(["window", "calmar"], ascending=[True, False])
    variants_df = pd.DataFrame(variants)

    params_out = str(args.out).replace(".xlsx", ".json")
    params_obj = {
        "base_params": str(args.base_params),
        "trades": str(args.trades),
        "processed_dir": str(args.processed_dir),
        "trend_liquidity": str(args.trend_liquidity),
        "trend_liquidity_kama": str(args.trend_liquidity_kama),
        "kama_low_z": float(args.kama_low_z),
        "kama_high_z": float(args.kama_high_z),
        "kama_slope_days": int(args.kama_slope_days),
        "variants": variants,
    }
    Path(params_out).write_text(json.dumps(params_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    with pd.ExcelWriter(str(args.out), engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="summary", index=False)
        variants_df.to_excel(w, sheet_name="variants", index=False)

        # test window details
        for vname, eq in eq_test.items():
            df = pd.DataFrame({"date": eq.index, "equity": eq.values})
            df.to_excel(w, sheet_name=_safe_sheet(f"test_eq_{vname}"), index=False)
        for vname, df in sel_test.items():
            df.to_excel(w, sheet_name=_safe_sheet(f"test_sel_{vname}"), index=False)
        for vname, df in cand_test.items():
            df.to_excel(w, sheet_name=_safe_sheet(f"test_cand_{vname}"), index=False)
        for vname, df in macro_test.items():
            df.to_excel(w, sheet_name=_safe_sheet(f"test_macro_{vname}"), index=False)

    print(f"已输出: {args.out}")
    print(f"已输出: {params_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
