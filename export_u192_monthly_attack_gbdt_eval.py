"""
评估：U192（月度、period_end）攻势版 baseline（线性14因子） vs GBDT打分器（非线性）。

只替换“打分/排序”这一层：
- 交易信号与交易明细不变（来自 trades xlsx）
- 候选池弱过滤不变（base_params.selection.candidate_pool）
- 组合构造（pool_size/core_slots/buffer/min_hold/corr_threshold 等）不变

输出：Excel（可直接打开对比）
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf
from sweep_u192_monthly_regime_gate import _load_universe_and_names, _merge_eligibility


def _period_returns(equity: pd.Series, bench: pd.Series, freq: str) -> pd.DataFrame:
    equity = equity.sort_index()
    bench = bench.sort_index().reindex(equity.index).ffill()
    eq_end = equity.resample(freq).last()
    bn_end = bench.resample(freq).last()
    eq_ret = eq_end.pct_change().dropna()
    bn_ret = bn_end.pct_change().dropna()
    eq_ret, bn_ret = eq_ret.align(bn_ret, join="inner")
    out = pd.DataFrame({"strategy": eq_ret.astype(float), "hs300": bn_ret.astype(float)})
    out["diff"] = out["strategy"] - out["hs300"]
    out["win"] = out["strategy"] > out["hs300"]
    return out


def _win_rate(df: pd.DataFrame, col: str) -> float:
    s = df[col].dropna()
    return float(s.mean()) if len(s) else float("nan")


def _load_model_bundle(path: str) -> Tuple[object, List[str], dict]:
    obj = joblib.load(str(path))
    if isinstance(obj, dict) and "model" in obj and "features" in obj:
        return obj["model"], list(obj["features"]), dict(obj)
    # allow raw sklearn estimator
    return obj, list(ors.FEATURES), {"model": obj, "features": list(ors.FEATURES)}


def main() -> int:
    p = argparse.ArgumentParser(description="Export U192 monthly attack baseline vs GBDT scorer")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--model", required=True, help="train_u192_gbdt_score_model.py 输出的 .joblib")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")

    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2026-01-09")
    p.add_argument("--out", default="")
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
    str_min_trades = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    # candidate pool
    cp = sel.get("candidate_pool", {}) if isinstance(sel.get("candidate_pool", {}), dict) else {}
    cand_topk = int(cp.get("pool_size", 50))
    cand_min_trades = int(cp.get("min_trades", 10))
    cand_max_stale = int(cp.get("max_stale_days", 10))
    cand_min_close_obs = int(cp.get("min_close_obs", 252))
    cand_method = str(cp.get("method", "effectiveness_rank")).strip() or "effectiveness_rank"
    eff_w = cp.get("effectiveness_rank_weights", {}) if isinstance(cp.get("effectiveness_rank_weights", {}), dict) else {}
    cand_w_mean = float(eff_w.get("str_mean", 0.4))
    cand_w_tstat = float(eff_w.get("str_tstat", 0.3))
    cand_w_win = float(eff_w.get("str_win", 0.2))
    cand_w_n = float(eff_w.get("str_n", 0.1))

    # model bundle (决定需要加载/构造哪些特征列)
    model, model_features, bundle = _load_model_bundle(str(args.model))
    indicator_features = [str(f) for f in model_features if not str(f).startswith("str_")]

    # load data
    universe, code_to_name = _load_universe_and_names(str(args.trades))
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    indicators = ors.load_indicators(str(args.processed_dir), universe, extra_cols=indicator_features)
    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source=poshold_source,
        position_hold_threshold=float(position_hold_threshold),
    )

    # benchmark (HS300)
    hs300_close: Optional[pd.Series] = None
    if "000300" in indicators and "close" in indicators["000300"].columns:
        hs300_close = pd.to_numeric(indicators["000300"]["close"], errors="coerce").dropna()
    else:
        bench = ors.load_indicators(str(args.processed_dir), ["000300"]).get("000300")
        if bench is not None and not bench.empty and "close" in bench.columns:
            hs300_close = pd.to_numeric(bench["close"], errors="coerce").dropna()
    if hs300_close is None or hs300_close.empty:
        raise RuntimeError("无法读取 000300 的 close")

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)
    prep = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        indicator_features=indicator_features,
        start_cut=start,
        end_cut=end,
        frequency="monthly",
        rebalance_timing="period_end",
        corr_lookback=int(corr_lookback),
        smooth_window=int(smooth_window),
        str_lookback_days=int(str_lookback_days),
        str_shrink_k=float(str_shrink_k),
        str_min_trades=int(str_min_trades),
        elig_min_trades=int(elig_min_trades),
    )

    # eligibility (TopK pool)
    if cand_method == "effectiveness":
        cand = ors.build_effectiveness_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            strat_feats_by_rebalance=prep.strat_feats_by_decision,
            universe=prep.universe,
            topk=int(cand_topk),
            min_trades=int(cand_min_trades),
            min_expect=float(cp.get("min_expect", 0.007)),
            min_tstat=float(cp.get("min_tstat", 2.0)),
            max_stale_days=int(cand_max_stale),
            min_close_obs=int(cand_min_close_obs),
        )
    elif cand_method == "hybrid_eff_mom":
        cand = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            ranked_by_rebalance=prep.ranked_by_decision,
            universe=prep.universe,
            topk=int(cand_topk),
            w_eff=float(cp.get("w_eff", 0.65)),
            eff_w_mean=float(cand_w_mean),
            eff_w_tstat=float(cand_w_tstat),
            eff_w_win=float(cand_w_win),
            eff_w_n=float(cand_w_n),
            min_trades=int(cand_min_trades),
            max_stale_days=int(cand_max_stale),
            min_close_obs=int(cand_min_close_obs),
        )
    else:
        cand = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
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
    elig = _merge_eligibility(base=prep.eligible_by_decision, extra=cand, min_needed=int(pool_size))

    # baseline
    eq_b_df, sel_b, met_b, trades_b, turn_b, _ = ors.simulate_periodic_pool_mtm(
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
    )
    eq_b = eq_b_df.set_index("date")["equity"].astype(float).sort_index()

    # model scores
    scores_by_decision: Dict[pd.Timestamp, Dict[str, float]] = {}
    for d in prep.decision_dates:
        d = pd.to_datetime(d)
        ranked = prep.ranked_by_decision.get(d)
        if ranked is None or ranked.empty:
            continue
        codes = sorted([str(c) for c in (elig.get(d) or set(prep.universe)) if str(c).strip()])
        if not codes:
            continue
        X = ranked.reindex(codes).copy()
        for f in model_features:
            if f not in X.columns:
                X[str(f)] = np.nan
        X = X[model_features]
        y_pred = model.predict(X)
        scores_by_decision[d] = {str(c): float(v) for c, v in zip(codes, y_pred) if np.isfinite(float(v))}

    # candidate (GBDT scorer)
    eq_c_df, sel_c, met_c, trades_c, turn_c, _ = ors.simulate_periodic_pool_mtm(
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
        scores_by_rebalance=scores_by_decision,
        ranked_by_rebalance=prep.ranked_by_decision,
        corr_by_rebalance=prep.corr_by_decision,
        eligible_by_rebalance=elig,
        core_codes=[],
        core_slots=int(core_slots),
        corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(delta_base),
        min_hold_rebalances=int(min_hold_base),
    )
    eq_c = eq_c_df.set_index("date")["equity"].astype(float).sort_index()

    # returns vs HS300
    m_b = _period_returns(eq_b, hs300_close, "ME")
    q_b = _period_returns(eq_b, hs300_close, "QE")
    y_b = _period_returns(eq_b, hs300_close, "YE")
    m_c = _period_returns(eq_c, hs300_close, "ME")
    q_c = _period_returns(eq_c, hs300_close, "QE")
    y_c = _period_returns(eq_c, hs300_close, "YE")

    def _merge_period(base_df: pd.DataFrame, cand_df: pd.DataFrame) -> pd.DataFrame:
        base_df = base_df.rename(columns={"strategy": "baseline", "diff": "baseline_alpha", "win": "baseline_win"})
        cand_df = cand_df.rename(columns={"strategy": "candidate", "diff": "candidate_alpha", "win": "candidate_win"})
        out = base_df[["baseline", "hs300", "baseline_alpha", "baseline_win"]].join(
            cand_df[["candidate", "candidate_alpha", "candidate_win"]],
            how="outer",
        )
        return out.sort_index()

    monthly = _merge_period(m_b, m_c)
    quarterly = _merge_period(q_b, q_c)
    yearly = _merge_period(y_b, y_c)

    summary = pd.DataFrame(
        [
            {
                "case": "baseline",
                "cagr": float(met_b.get("cagr", np.nan)),
                "max_drawdown": float(met_b.get("max_drawdown", np.nan)),
                "calmar": float(met_b.get("calmar", np.nan)),
                "trades": int(trades_b),
                "turnover": float(turn_b),
                "monthly_winrate_vs_hs300": _win_rate(monthly, "baseline_win"),
                "quarterly_winrate_vs_hs300": _win_rate(quarterly, "baseline_win"),
            },
            {
                "case": "candidate",
                "cagr": float(met_c.get("cagr", np.nan)),
                "max_drawdown": float(met_c.get("max_drawdown", np.nan)),
                "calmar": float(met_c.get("calmar", np.nan)),
                "trades": int(trades_c),
                "turnover": float(turn_c),
                "monthly_winrate_vs_hs300": _win_rate(monthly, "candidate_win"),
                "quarterly_winrate_vs_hs300": _win_rate(quarterly, "candidate_win"),
            },
        ]
    )

    next_pool = ""
    if not sel_c.empty:
        last = sel_c.sort_values("decision_date").iloc[-1]
        next_pool = str(last.get("selected", ""))

    cfg_rows = [
        ("base_params", str(args.base_params)),
        ("model", str(args.model)),
        ("model_features", ",".join([str(x) for x in model_features])),
        ("trades", str(args.trades)),
        ("processed_dir", str(args.processed_dir)),
        ("start", str(start.date())),
        ("end", str(end.date())),
        ("candidate_pool_method", str(cand_method)),
        ("candidate_pool_size", int(cand_topk)),
        ("pool_size", int(pool_size)),
        ("core_slots", int(core_slots)),
        ("corr_threshold", float(corr_threshold)),
        ("buffer_base", int(buffer_base)),
        ("score_keep_delta_base", float(delta_base)),
        ("min_hold_base", int(min_hold_base)),
        ("next_period_pool_from_last_decision_date", next_pool),
    ]
    cfg_df = pd.DataFrame(cfg_rows, columns=["key", "value"])

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = str(args.out).strip() or f"归档_20260106_稳健版/xlsx/ml_gbdt/eval_u192_monthly_attack_gbdt_{ts}.xlsx"
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(out, engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="summary", index=False)
        cfg_df.to_excel(w, sheet_name="config", index=False)
        pd.DataFrame({"code": universe, "name": [code_to_name.get(c, "") for c in universe]}).to_excel(w, sheet_name="universe", index=False)
        eq_b.rename("equity").reset_index().to_excel(w, sheet_name="equity_baseline", index=False)
        eq_c.rename("equity").reset_index().to_excel(w, sheet_name="equity_candidate", index=False)
        sel_b.to_excel(w, sheet_name="sel_baseline", index=False)
        sel_c.to_excel(w, sheet_name="sel_candidate", index=False)
        monthly.reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="monthly", index=False)
        quarterly.reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="quarterly", index=False)
        yearly.reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="yearly", index=False)

    print(f"OK -> {out}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
