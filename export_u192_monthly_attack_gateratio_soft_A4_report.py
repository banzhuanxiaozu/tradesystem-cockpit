"""
输出报告：U192（月度、period_end）攻势版 baseline Top50（3y rolling effectiveness_rank）
vs A4「soft ratio gate」多窗口 Top50（3y + 12m），并给出完整回测报告（净值/选池/月季年胜率）。

A4 逻辑（只替换“候选池（Top50）”这一层，不改交易信号与14因子权重）：
- long: 3y rolling str_* effectiveness_rank（来自 base params 的 str_lookback_days）
- short: 12m rolling str_* effectiveness_rank（sell < asof 的已实现交易，PIT）
- 宏观：趋势流动性比例 vs KAMA -> macro_state（risk_on/neutral/risk_off）
- risk_off_index 保险丝：若该指数在 asof 为 risk_off -> w_short=0
- ratio pair（A/B）门控：risk_on / transition / risk_off
- w_short 映射（仅当 macro_state=risk_on 且 risk_off_index!=risk_off）：
  - ratio risk_on:    w_short = w_on
  - ratio transition: w_short = w_on * trans_weight
  - ratio risk_off:   w_short = 0
- 组合：score = w_long*score_long + w_short*score_short（w_long = 1-w_short）

默认参数取自 A4 网格中“VAL不退化约束下”最优：
- risk_off_index=000300, ratio_pair=000852/000300, w_on=0.30, trans_weight=0.75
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


def _asof_align_obj(series: pd.Series, dates: List[pd.Timestamp], default: str) -> pd.Series:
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


def _regime_to_macro_state(regime: str) -> str:
    r = str(regime).strip().lower()
    if r in {"spring", "summer"}:
        return "risk_on"
    if r in {"autumn", "winter"}:
        return "risk_off"
    return "neutral"


def _ratio_regime_series(*, indicators: Dict[str, pd.DataFrame], a: str, b: str) -> pd.Series:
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


def _period_returns(equity: pd.Series, bench: pd.Series, freq: str) -> pd.DataFrame:
    equity = equity.sort_index()
    bench = bench.sort_index().reindex(equity.index).ffill()
    eq_end = equity.resample(freq).last()
    bn_end = bench.resample(freq).last()
    eq_ret = eq_end.pct_change().dropna()
    bn_ret = bn_end.pct_change().dropna()
    eq_ret, bn_ret = eq_ret.align(bn_ret, join="inner")
    out = pd.DataFrame({"strategy": eq_ret.astype(float), "hs300": bn_ret.astype(float)})
    out["alpha"] = out["strategy"] - out["hs300"]
    out["win"] = out["strategy"] > out["hs300"]
    return out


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


def _simulate_once(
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
) -> Tuple[pd.Series, pd.DataFrame, Dict[str, float], int, float, pd.Series]:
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
    return equity, sel, met, int(executed), float(turnover), trades_by_year


def main() -> int:
    p = argparse.ArgumentParser(description="Export U192 attack report: A4 soft ratio gate candidate pool")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2026-01-09")
    p.add_argument("--trend-liquidity", default="总量策略/data/market_indicators/trend_liquidity_ratio_latest.pkl")
    p.add_argument("--trend-liquidity-kama", default="总量策略/data/market_indicators/trend_liquidity_ratio_kama_latest.pkl")
    p.add_argument("--kama-low-z", type=float, default=-0.8)
    p.add_argument("--kama-high-z", type=float, default=0.8)
    p.add_argument("--kama-slope-days", type=int, default=20)
    p.add_argument("--risk-off-index", default="000300")
    p.add_argument("--ratio-pair", default="000852/000300")
    p.add_argument("--w-on", type=float, default=0.30)
    p.add_argument("--trans-weight", type=float, default=0.75)
    p.add_argument("--short-lb", type=int, default=252, help="短窗 lookback（交易日），默认252≈12m")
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

    risk_off_index = ors.normalize_index_code(str(args.risk_off_index))
    if not risk_off_index:
        raise ValueError("risk-off-index 为空")

    if "/" not in str(args.ratio_pair):
        raise ValueError("ratio-pair 格式应为 'A/B'")
    a0, b0 = str(args.ratio_pair).split("/", 1)
    a = ors.normalize_index_code(a0)
    b = ors.normalize_index_code(b0)
    if not a or not b:
        raise ValueError(f"ratio-pair 解析失败: {args.ratio_pair}")

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    universe, code_to_name = _load_universe_and_names(str(args.trades))
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    if not trades_all_global:
        raise RuntimeError("未加载到交易记录（trades为空）")

    indicators = ors.load_indicators(str(args.processed_dir), universe)
    # ensure needed indices exist for gate
    needed = [risk_off_index, a, b]
    for c in needed:
        if c in indicators:
            continue
        extra = ors.load_indicators(str(args.processed_dir), [c]).get(c)
        if extra is None or extra.empty:
            raise RuntimeError(f"缺失指数 {c} 的指标数据，无法做门控/比值")
        indicators[c] = extra

    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source=str(poshold_source),
        position_hold_threshold=float(position_hold_threshold),
    )

    # benchmark close (HS300)
    hs300_close: pd.Series
    if "000300" in indicators and "close" in indicators["000300"].columns:
        hs300_close = pd.to_numeric(indicators["000300"]["close"], errors="coerce").dropna()
    else:
        bench = ors.load_indicators(str(args.processed_dir), ["000300"]).get("000300")
        if bench is None or bench.empty or "close" not in bench.columns:
            raise RuntimeError("无法读取 000300 的 close，用于计算基准胜率")
        hs300_close = pd.to_numeric(bench["close"], errors="coerce").dropna()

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
        str_lookback_days=int(str_lookback_days_long),
        str_shrink_k=float(str_shrink_k),
        str_min_trades=int(str_min_trades_tstat),
        elig_min_trades=int(elig_min_trades),
    )

    # baseline candidate pool (long-only effectiveness_rank)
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
    eq_base, sel_base, met_base, trades_base, turn_base, tr_y_base = _simulate_once(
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

    # macro state by decision
    ratio = tl.load_series(str(args.trend_liquidity))
    kama = tl.load_series(str(args.trend_liquidity_kama))
    _, table = tl.build_macro_m_kama_regime(
        ratio=ratio,
        kama=kama,
        low_z=float(args.kama_low_z),
        high_z=float(args.kama_high_z),
        slope_days=int(args.kama_slope_days),
    )
    decision_dates = pd.to_datetime(prep.decision_dates)
    macro_regime = _asof_align_obj(table["regime"].astype(str), decision_dates.tolist(), default="neutral")
    macro_state = macro_regime.map(_regime_to_macro_state).astype(str)

    idx_reg = pd.Series(
        [_index_regime(prep.indicators, d, code=risk_off_index) for d in decision_dates],
        index=decision_dates,
        dtype=object,
    ).astype(str)
    ratio_daily = _ratio_regime_series(indicators=prep.indicators, a=a, b=b)
    ratio_reg = _asof_align_obj(ratio_daily.astype(str), decision_dates.tolist(), default="transition").astype(str)

    w_on = float(np.clip(float(args.w_on), 0.0, 1.0))
    tw = float(np.clip(float(args.trans_weight), 0.0, 1.0))
    w_short_map: Dict[pd.Timestamp, float] = {}
    gate_rows = []
    for d in decision_dates:
        ms = str(macro_state.loc[d])
        ir = str(idx_reg.loc[d])
        rr = str(ratio_reg.loc[d])
        ws = 0.0
        if ir == "risk_off":
            ws = 0.0
        elif ms != "risk_on":
            ws = 0.0
        else:
            if rr == "risk_on":
                ws = float(w_on)
            elif rr == "transition":
                ws = float(w_on) * float(tw)
            else:
                ws = 0.0
        ws = float(np.clip(ws, 0.0, 1.0))
        w_short_map[pd.to_datetime(d)] = ws
        gate_rows.append(
            {
                "decision_date": pd.to_datetime(d),
                "macro_regime": str(macro_regime.loc[d]),
                "macro_state": ms,
                "risk_off_index": str(risk_off_index),
                "risk_off_index_regime": ir,
                "ratio_pair": f"{a}/{b}",
                "ratio_regime": rr,
                "w_short": float(ws),
                "w_long": float(1.0 - float(ws)),
            }
        )
    w_long_map = {d: float(1.0 - float(v)) for d, v in w_short_map.items()}
    gate_table = pd.DataFrame(gate_rows).sort_values("decision_date")

    # precompute short feats (12m) to avoid recompute
    short_lb = int(args.short_lb)
    short_feats = ors.compute_strategy_features_by_rebalance(
        trades=prep.trades_all,
        rebalance_dates=decision_dates.tolist(),
        universe=prep.universe,
        lookback_days=int(short_lb),
        shrink_k=float(str_shrink_k),
        min_trades=int(str_min_trades_tstat),
    )
    cand_soft = ors.build_effectiveness_rank_mw_topk_eligibility_by_rebalance(
        indicators=prep.indicators,
        strat_feats_long_by_rebalance=prep.strat_feats_by_decision,
        universe=prep.universe,
        topk=int(cand_topk),
        min_trades_long=int(cand_min_trades_long),
        w_mean=float(cand_w_mean),
        w_tstat=float(cand_w_tstat),
        w_win=float(cand_w_win),
        w_n=float(cand_w_n),
        short_lookback_days=[int(short_lb)],
        trades_for_short=None,
        short_shrink_k=float(str_shrink_k),
        short_min_trades_tstat=int(str_min_trades_tstat),
        min_trades_short=3,
        short_agg="mean",
        w_long_score=1.0,
        w_short_score=0.0,
        w_delta_score=0.0,
        w_long_score_by_rebalance=w_long_map,
        w_short_score_by_rebalance=w_short_map,
        w_delta_score_by_rebalance=None,
        max_stale_days=int(cand_max_stale),
        min_close_obs=int(cand_min_close_obs),
        short_strat_feats_by_lb={int(short_lb): short_feats},
    )
    elig_cand = _merge_eligibility(base=prep.eligible_by_decision, extra=cand_soft, min_needed=int(pool_size))
    eq_cand, sel_cand, met_cand, trades_cand, turn_cand, tr_y_cand = _simulate_once(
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
        eligible_by_decision=elig_cand,
    )

    # period performance vs HS300
    monthly_base = _period_returns(eq_base, hs300_close, "ME")
    monthly_cand = _period_returns(eq_cand, hs300_close, "ME")
    quarterly_base = _period_returns(eq_base, hs300_close, "QE")
    quarterly_cand = _period_returns(eq_cand, hs300_close, "QE")
    yearly_base = _period_returns(eq_base, hs300_close, "YE")
    yearly_cand = _period_returns(eq_cand, hs300_close, "YE")

    def _merge_period(base_df: pd.DataFrame, cand_df: pd.DataFrame) -> pd.DataFrame:
        base_df = base_df.rename(
            columns={"strategy": "baseline", "alpha": "baseline_alpha", "win": "baseline_win"}
        )
        cand_df = cand_df.rename(
            columns={"strategy": "candidate", "alpha": "candidate_alpha", "win": "candidate_win"}
        )
        out = base_df[["baseline", "hs300", "baseline_alpha", "baseline_win"]].join(
            cand_df[["candidate", "candidate_alpha", "candidate_win"]],
            how="outer",
        )
        return out.sort_index()

    monthly = _merge_period(monthly_base, monthly_cand)
    quarterly = _merge_period(quarterly_base, quarterly_cand)
    yearly = _merge_period(yearly_base, yearly_cand)

    def _win_rate(df: pd.DataFrame, col: str) -> float:
        s = df[col].dropna()
        return float(s.mean()) if len(s) else float("nan")

    def _max_trades_per_year(s: pd.Series) -> int:
        if s is None or s.empty:
            return 0
        v = pd.to_numeric(s, errors="coerce")
        v = v.dropna()
        return int(v.max()) if len(v) else 0

    summary = pd.DataFrame(
        [
            {
                "case": "baseline_long",
                "start": str(start.date()),
                "end": str(end.date()),
                "cagr": float(met_base.get("cagr", np.nan)),
                "max_drawdown": float(met_base.get("max_drawdown", np.nan)),
                "calmar": float(met_base.get("calmar", np.nan)),
                "trades": int(trades_base),
                "turnover": float(turn_base),
                "max_trades_per_year": _max_trades_per_year(tr_y_base),
                "monthly_winrate_vs_hs300": _win_rate(monthly, "baseline_win"),
                "quarterly_winrate_vs_hs300": _win_rate(quarterly, "baseline_win"),
            },
            {
                "case": "candidate_A4_soft_ratio_gate",
                "start": str(start.date()),
                "end": str(end.date()),
                "cagr": float(met_cand.get("cagr", np.nan)),
                "max_drawdown": float(met_cand.get("max_drawdown", np.nan)),
                "calmar": float(met_cand.get("calmar", np.nan)),
                "trades": int(trades_cand),
                "turnover": float(turn_cand),
                "max_trades_per_year": _max_trades_per_year(tr_y_cand),
                "monthly_winrate_vs_hs300": _win_rate(monthly, "candidate_win"),
                "quarterly_winrate_vs_hs300": _win_rate(quarterly, "candidate_win"),
            },
        ]
    )

    # output
    if not str(args.out).strip():
        args.out = "归档_20260106_稳健版/xlsx/eval_u192_monthly_attack_core1_corr098_fee1bp_gateRatioSoftA4_20220101_to20260109.xlsx"

    universe_df = pd.DataFrame(
        [{"code": str(c), "name": str(code_to_name.get(str(c), "")) or _infer_name_from_processed(str(args.processed_dir), str(c))} for c in universe]
    )

    cfg_rows = [
        ("base_params", str(args.base_params)),
        ("trades", str(args.trades)),
        ("processed_dir", str(args.processed_dir)),
        ("window", f"{start.date()}..{end.date()}"),
        ("frequency", "monthly"),
        ("rebalance_timing", "period_end"),
        ("pool_size", int(pool_size)),
        ("core_slots", int(core_slots)),
        ("buffer", int(buffer_base)),
        ("score_keep_delta", float(delta_base)),
        ("min_hold_rebalances", int(min_hold_base)),
        ("corr_lookback", int(corr_lookback)),
        ("corr_threshold", float(corr_threshold)),
        ("candidate_pool_size", int(cand_topk)),
        ("candidate_min_trades_long", int(cand_min_trades_long)),
        ("candidate_max_stale_days", int(cand_max_stale)),
        ("candidate_min_close_obs", int(cand_min_close_obs)),
        ("candidate_eff_w_mean", float(cand_w_mean)),
        ("candidate_eff_w_tstat", float(cand_w_tstat)),
        ("candidate_eff_w_win", float(cand_w_win)),
        ("candidate_eff_w_n", float(cand_w_n)),
        ("long_str_lookback_days", int(str_lookback_days_long)),
        ("short_lb_days", int(short_lb)),
        ("min_trades_short", 3),
        ("risk_off_index", str(risk_off_index)),
        ("ratio_pair", f"{a}/{b}"),
        ("w_on", float(w_on)),
        ("trans_weight", float(tw)),
        ("gate_wshort_pos_n", int((gate_table["w_short"] > 0).sum()) if not gate_table.empty else 0),
        ("gate_wshort_avg", float(gate_table["w_short"].mean()) if not gate_table.empty else 0.0),
        ("gate_wshort_max", float(gate_table["w_short"].max()) if not gate_table.empty else 0.0),
        ("kama_low_z", float(args.kama_low_z)),
        ("kama_high_z", float(args.kama_high_z)),
        ("kama_slope_days", int(args.kama_slope_days)),
        ("trend_liquidity", str(args.trend_liquidity)),
        ("trend_liquidity_kama", str(args.trend_liquidity_kama)),
        ("generated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    ]
    cfg_df = pd.DataFrame(cfg_rows, columns=["key", "value"])

    with pd.ExcelWriter(str(args.out), engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="summary", index=False)
        cfg_df.to_excel(w, sheet_name="config", index=False)
        universe_df.to_excel(w, sheet_name="universe", index=False)
        eq_base.rename("equity").to_frame().reset_index().rename(columns={"index": "date"}).to_excel(
            w, sheet_name="equity_baseline", index=False
        )
        eq_cand.rename("equity").to_frame().reset_index().rename(columns={"index": "date"}).to_excel(
            w, sheet_name="equity_candidate", index=False
        )
        sel_base.to_excel(w, sheet_name="sel_baseline", index=False)
        sel_cand.to_excel(w, sheet_name="sel_candidate", index=False)
        gate_table.to_excel(w, sheet_name="gate_states", index=False)
        monthly.reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="monthly", index=False)
        quarterly.reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="quarterly", index=False)
        yearly.reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="yearly", index=False)

    print(f"已输出: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

