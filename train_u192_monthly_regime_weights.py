"""
训练：U192（月度，period_end）——“宏观状态切换权重”的轮动选池方案

用户意图（本轮）：
- 认为宏观状态（趋势流动性比例×KAMA）更有意义，希望在不同状态下使用不同的打分权重参数
- 目标函数以“验证窗表现”为准（walk-forward）：train 生成候选，val 选最优，test 冻结评估

实现要点（无未来信息）：
- 状态：用 analyze_trend_liquidity_ratio_integration.build_macro_m_kama_regime 得到 5态（spring/summer/autumn/winter/neutral）
- 默认做 3态映射以防过拟合：
    risk_on  = spring + summer
    neutral  = neutral
    risk_off = autumn + winter
- 每个决策日(asof，period_end)确定当期状态，下一期(下月)选池时使用该状态对应的权重
- 权重搜索：对每个状态各采样一组 Dirichlet 权重（14因子），并可用 mix_strength 向基准权重做收缩
    w_eff(reg) = normalize((1-mix)*w_base + mix*w_reg)
- 评价：用 simulate_periodic_pool_mtm(MTM盯市) 计算 CAGR/MaxDD/Calmar/Trades/Turnover

输出：
- params JSON：保存最优“状态->权重”与宏观参数
- xlsx：trials + best + equity/selection（train/val/test）+ regime 统计
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import analyze_trend_liquidity_ratio_integration as tl
import optimize_rotation_score as ors
import walk_forward_overfit_check as wf


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    train_cagr_tol: float
    train_dd_worse: float
    val_cagr_tol: float
    val_dd_worse: float
    pick_mode: str  # "val_calmar" | "robust_calmar" | "val_cagr" | "min_trades"


def _parse_window(s: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    s = str(s).strip()
    if ".." not in s:
        raise ValueError("window must be like YYYY-MM-DD..YYYY-MM-DD")
    a, b = s.split("..", 1)
    return pd.to_datetime(a.strip()), pd.to_datetime(b.strip())


def _merge_eligibility(
    *,
    base: Dict[pd.Timestamp, set[str]],
    extra: Dict[pd.Timestamp, set[str]],
    min_needed: int,
) -> Dict[pd.Timestamp, set[str]]:
    if not base:
        return extra
    out: Dict[pd.Timestamp, set[str]] = {}
    for d, s in extra.items():
        d = pd.to_datetime(d)
        s2 = set(s)
        b = base.get(d)
        if b:
            inter = set(b).intersection(s2)
            out[d] = inter if len(inter) >= int(min_needed) else s2
        else:
            out[d] = s2
    return out


def _asof_align_object(series: pd.Series, dates: Iterable[pd.Timestamp]) -> pd.Series:
    s = series.dropna().astype(str).sort_index()
    if s.empty:
        return pd.Series([None for _ in dates], index=pd.to_datetime(list(dates)), dtype=object)
    idx = s.index.values
    vals = s.values
    dt = pd.to_datetime(pd.Index(list(dates))).values.astype("datetime64[ns]")
    pos = np.searchsorted(idx, dt, side="right") - 1
    out: List[Optional[str]] = []
    for p in pos:
        if int(p) < 0:
            out.append(None)
        else:
            out.append(str(vals[int(p)]))
    return pd.Series(out, index=pd.to_datetime(pd.Index(list(dates))), dtype=object)


def _map_regime(reg5: Optional[str], mode: str) -> str:
    r = str(reg5 or "neutral")
    if mode == "5state":
        return r if r in {"spring", "summer", "autumn", "winter", "neutral"} else "neutral"
    # default: 3state
    if r in {"spring", "summer"}:
        return "risk_on"
    if r in {"autumn", "winter"}:
        return "risk_off"
    return "neutral"


def _normalize_mix(base: Dict[str, float], other: Dict[str, float], mix: float) -> Dict[str, float]:
    mix = float(np.clip(float(mix), 0.0, 1.0))
    out = {k: (1.0 - mix) * float(base.get(k, 0.0)) + mix * float(other.get(k, 0.0)) for k in base.keys()}
    return ors.normalize_weights(out)


def _feasible(
    *,
    met: Dict[str, float],
    base: Dict[str, float],
    cagr_tol: float,
    dd_worse: float,
) -> bool:
    cagr = float(met.get("cagr", np.nan))
    dd = float(met.get("max_drawdown", np.nan))
    base_cagr = float(base.get("cagr", np.nan))
    base_dd = float(base.get("max_drawdown", np.nan))
    if not np.isfinite(cagr) or not np.isfinite(dd) or not np.isfinite(base_cagr) or not np.isfinite(base_dd):
        return False
    return (cagr >= base_cagr - float(cagr_tol)) and (dd >= base_dd - float(dd_worse))


def _pick_score(row: dict, mode: str) -> float:
    mode = str(mode)
    if mode == "val_cagr":
        return float(row.get("val_cagr", -1e18))
    if mode == "val_calmar":
        return float(row.get("val_calmar", -1e18))
    if mode == "robust_calmar":
        return float(min(row.get("train_calmar", -1e18), row.get("val_calmar", -1e18)))
    if mode == "min_trades":
        return float(row.get("val_trades", 1e18))
    raise ValueError(f"unsupported pick_mode: {mode}")


def _simulate_once(
    *,
    prep: wf.WindowPrep,
    eligible_by_decision: Dict[pd.Timestamp, set[str]],
    weights_base: Dict[str, float],
    weights_by_decision: Optional[Dict[pd.Timestamp, Dict[str, float]]],
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    score_keep_delta: float,
    min_hold_rebalances: int,
) -> Tuple[pd.Series, pd.DataFrame, Dict[str, float], int, float]:
    eq, sel_hist, met, trades_n, turnover, _ = ors.simulate_periodic_pool_mtm(
        trades=prep.trades_eval,
        indicators=prep.indicators,
        trading_dates=prep.calendar,
        rebalance_dates=prep.rebalance_dates,
        universe=prep.universe,
        pool_size=int(pool_size),
        weights=weights_base,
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
        weights_by_rebalance=weights_by_decision,
    )
    equity = eq.set_index("date")["equity"].astype(float).sort_index()
    return equity, sel_hist, met, int(trades_n), float(turnover)


def _load_universe_and_names(trades_xlsx: str) -> Tuple[List[str], Dict[str, str]]:
    df = pd.read_excel(trades_xlsx, usecols=["指数代码", "指数名称"])
    df = df.dropna(subset=["指数代码"]).copy()
    df["code"] = df["指数代码"].map(ors.normalize_index_code)
    df["name"] = df["指数名称"].astype(str)
    df = df[df["code"].astype(str).str.strip().astype(bool)]
    codes = sorted(dict.fromkeys(df["code"].astype(str).tolist()))
    name_map: Dict[str, str] = {}
    for c, g in df.groupby("code"):
        vc = g["name"].value_counts()
        if not vc.empty:
            name_map[str(c)] = str(vc.index[0])
    return codes, name_map


def _weights_df(weights: Dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([{"feature": k, "weight": float(weights.get(k, 0.0))} for k in ors.FEATURES]).sort_values("weight", ascending=False)


def main() -> int:
    p = argparse.ArgumentParser(description="Train U192 monthly regime-switching weights (macro regime -> weights)")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--trend-liquidity", default="总量策略/data/market_indicators/trend_liquidity_ratio_latest.pkl")
    p.add_argument("--trend-liquidity-kama", default="总量策略/data/market_indicators/trend_liquidity_ratio_kama_latest.pkl")

    p.add_argument("--train-window", default="2016-01-01..2021-12-31")
    p.add_argument("--val-window", default="2022-01-01..2023-12-31")
    p.add_argument("--test-window", default="2024-01-01..2025-12-31")
    p.add_argument("--eval-window", default="2022-01-01..2026-01-09")

    p.add_argument("--kama-low-z", type=float, default=-0.8)
    p.add_argument("--kama-high-z", type=float, default=0.8)
    p.add_argument("--kama-slope-days", type=int, default=20)
    p.add_argument("--regime-map", choices=["3state", "5state"], default="3state")

    p.add_argument("--trials", type=int, default=800)
    p.add_argument("--alpha", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--mix-strength", type=float, default=0.6, help="对状态权重做收缩：0=退化为base；1=完全状态权重")

    p.add_argument("--scenario", default="robust_calmar", choices=["robust_calmar", "val_calmar", "val_cagr", "min_trades"])
    p.add_argument("--train-cagr-tol", type=float, default=0.0)
    p.add_argument("--train-dd-worse", type=float, default=0.03)
    p.add_argument("--val-cagr-tol", type=float, default=0.0)
    p.add_argument("--val-dd-worse", type=float, default=0.03)

    p.add_argument("--out-params", default="")
    p.add_argument("--out-xlsx", default="")
    args = p.parse_args()

    train_start, train_end = _parse_window(str(args.train_window))
    val_start, val_end = _parse_window(str(args.val_window))
    test_start, test_end = _parse_window(str(args.test_window))
    eval_start, eval_end = _parse_window(str(args.eval_window))

    base_params_path = str(args.base_params)
    base = json.loads(Path(base_params_path).read_text(encoding="utf-8"))
    sel = base.get("selection") or {}
    weights_base = sel.get("weights") or {}
    if not isinstance(weights_base, dict) or not weights_base:
        raise ValueError("base_params.selection.weights 为空或格式不正确")
    weights_base = ors.normalize_weights({str(k): float(v) for k, v in weights_base.items()})

    pool_size = int(base.get("pool_size", 4))
    core_slots = int(sel.get("core_slots", 0))
    corr_with_core = bool(sel.get("corr_with_core", True))
    corr_lookback = int(sel.get("corr_lookback", 120))
    corr_threshold = float(sel.get("corr_threshold", 0.95))
    buffer = int(sel.get("buffer", 6))
    score_keep_delta = float(sel.get("score_keep_delta", 0.0))
    min_hold = int(sel.get("min_hold_rebalances", 0))
    smooth_window = int(sel.get("smooth_window", 20))
    poshold_source = str(sel.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel.get("position_hold_threshold", 50.0))

    strat = sel.get("strategy_features", {}) if isinstance(sel.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 1095))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    cp = sel.get("candidate_pool", {}) if isinstance(sel.get("candidate_pool", {}), dict) else {}
    cand_enabled = bool(cp.get("enabled", True))
    cand_topk = int(cp.get("pool_size", 50))
    cand_method = str(cp.get("method", "effectiveness_rank")).strip() or "effectiveness_rank"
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
        raise RuntimeError("未加载到交易记录")
    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source=poshold_source,
        position_hold_threshold=float(position_hold_threshold),
    )

    # prepare windows
    prep_train = wf.prepare_window(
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
        str_min_trades=int(str_min_trades),
        elig_min_trades=int(elig_min_trades),
    )
    prep_val = wf.prepare_window(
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
        str_min_trades=int(str_min_trades),
        elig_min_trades=int(elig_min_trades),
    )
    prep_test = wf.prepare_window(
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
        str_min_trades=int(str_min_trades),
        elig_min_trades=int(elig_min_trades),
    )
    prep_eval = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=eval_start,
        end_cut=eval_end,
        frequency="monthly",
        rebalance_timing="period_end",
        corr_lookback=int(corr_lookback),
        smooth_window=int(smooth_window),
        str_lookback_days=int(str_lookback_days),
        str_shrink_k=float(str_shrink_k),
        str_min_trades=int(str_min_trades),
        elig_min_trades=int(elig_min_trades),
    )

    # build candidate pool eligibility (dynamic topK)
    if cand_enabled and int(cand_topk) > 0:
        if cand_method == "effectiveness":
            cand = ors.build_effectiveness_topk_eligibility_by_rebalance(
                indicators=prep_eval.indicators,
                strat_feats_by_rebalance=prep_eval.strat_feats_by_decision,
                universe=prep_eval.universe,
                topk=int(cand_topk),
                min_trades=int(cand_min_trades),
                min_expect=float(cp.get("min_expect", 0.007)),
                min_tstat=float(cp.get("min_tstat", 2.0)),
                max_stale_days=int(cand_max_stale),
                min_close_obs=int(cand_min_close_obs),
            )
        elif cand_method == "hybrid_eff_mom":
            cand = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
                indicators=prep_eval.indicators,
                ranked_by_rebalance=prep_eval.ranked_by_decision,
                universe=prep_eval.universe,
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
                indicators=prep_eval.indicators,
                strat_feats_by_rebalance=prep_eval.strat_feats_by_decision,
                universe=prep_eval.universe,
                topk=int(cand_topk),
                min_trades=int(cand_min_trades),
                w_mean=float(cand_w_mean),
                w_tstat=float(cand_w_tstat),
                w_win=float(cand_w_win),
                w_n=float(cand_w_n),
                max_stale_days=int(cand_max_stale),
                min_close_obs=int(cand_min_close_obs),
            )
    else:
        cand = {}

    elig_train = _merge_eligibility(base=prep_train.eligible_by_decision, extra=cand, min_needed=int(pool_size))
    elig_val = _merge_eligibility(base=prep_val.eligible_by_decision, extra=cand, min_needed=int(pool_size))
    elig_test = _merge_eligibility(base=prep_test.eligible_by_decision, extra=cand, min_needed=int(pool_size))
    elig_eval = _merge_eligibility(base=prep_eval.eligible_by_decision, extra=cand, min_needed=int(pool_size))

    # macro regimes on decision_dates (asof, i.e. period_end)
    ratio = tl.load_series(str(args.trend_liquidity))
    kama = tl.load_series(str(args.trend_liquidity_kama))
    _, macro_table = tl.build_macro_m_kama_regime(
        ratio=ratio,
        kama=kama,
        low_z=float(args.kama_low_z),
        high_z=float(args.kama_high_z),
        slope_days=int(args.kama_slope_days),
    )
    regime5 = macro_table["regime"].astype(str)
    all_decision_dates = sorted(
        pd.to_datetime(
            pd.Index(
                list(
                    set(prep_train.decision_dates)
                    | set(prep_val.decision_dates)
                    | set(prep_test.decision_dates)
                    | set(prep_eval.decision_dates)
                )
            )
        ).tolist()
    )
    reg5_by_dec = _asof_align_object(regime5, all_decision_dates)
    reg_by_dec = reg5_by_dec.map(lambda x: _map_regime(x, str(args.regime_map))).astype(str)
    reg_by_dec = reg_by_dec.fillna("neutral")

    regimes = sorted(dict.fromkeys([str(x) for x in reg_by_dec.dropna().tolist() if str(x).strip()]))
    if str(args.regime_map) == "3state":
        regimes = ["risk_on", "neutral", "risk_off"]
    else:
        regimes = ["spring", "summer", "neutral", "autumn", "winter"]

    regime_counts = reg_by_dec.value_counts().rename_axis("regime").reset_index(name="n")

    # baseline metrics (fixed weights)
    eq_tr_base, sel_tr_base, met_tr_base, trades_tr_base, turn_tr_base = _simulate_once(
        prep=prep_train,
        eligible_by_decision=elig_train,
        weights_base=weights_base,
        weights_by_decision=None,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold,
    )
    eq_va_base, sel_va_base, met_va_base, trades_va_base, turn_va_base = _simulate_once(
        prep=prep_val,
        eligible_by_decision=elig_val,
        weights_base=weights_base,
        weights_by_decision=None,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold,
    )
    eq_te_base, sel_te_base, met_te_base, trades_te_base, turn_te_base = _simulate_once(
        prep=prep_test,
        eligible_by_decision=elig_test,
        weights_base=weights_base,
        weights_by_decision=None,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold,
    )

    scenario = Scenario(
        name=str(args.scenario),
        description=str(args.scenario),
        train_cagr_tol=float(args.train_cagr_tol),
        train_dd_worse=float(args.train_dd_worse),
        val_cagr_tol=float(args.val_cagr_tol),
        val_dd_worse=float(args.val_dd_worse),
        pick_mode=str(args.scenario),
    )

    rng = np.random.default_rng(int(args.seed))
    mix_strength = float(np.clip(float(args.mix_strength), 0.0, 1.0))

    rows: List[dict] = []
    best: Optional[dict] = None
    best_score = -1e18
    best_trades = 10**18
    best_turn = 1e18

    # trial loop
    for i in range(int(args.trials)):
        # sample raw weights per regime
        w_raw: Dict[str, Dict[str, float]] = {}
        w_eff: Dict[str, Dict[str, float]] = {}
        for reg in regimes:
            w = ors.dirichlet_weights(rng, ors.FEATURES, alpha=float(args.alpha))
            w = ors.normalize_weights(w)
            w_raw[reg] = w
            w_eff[reg] = _normalize_mix(weights_base, w, mix_strength)

        # weights_by_decision map
        weights_by_dec: Dict[pd.Timestamp, Dict[str, float]] = {}
        for d in all_decision_dates:
            reg = str(reg_by_dec.get(pd.to_datetime(d), "neutral"))
            w = w_eff.get(reg)
            if w is None:
                w = weights_base
            weights_by_dec[pd.to_datetime(d)] = w

        # simulate train/val
        _, _, met_tr, trades_tr, turn_tr = _simulate_once(
            prep=prep_train,
            eligible_by_decision=elig_train,
            weights_base=weights_base,
            weights_by_decision=weights_by_dec,
            pool_size=pool_size,
            core_slots=core_slots,
            corr_with_core=corr_with_core,
            corr_lookback=corr_lookback,
            corr_threshold=corr_threshold,
            buffer=buffer,
            score_keep_delta=score_keep_delta,
            min_hold_rebalances=min_hold,
        )
        _, _, met_va, trades_va, turn_va = _simulate_once(
            prep=prep_val,
            eligible_by_decision=elig_val,
            weights_base=weights_base,
            weights_by_decision=weights_by_dec,
            pool_size=pool_size,
            core_slots=core_slots,
            corr_with_core=corr_with_core,
            corr_lookback=corr_lookback,
            corr_threshold=corr_threshold,
            buffer=buffer,
            score_keep_delta=score_keep_delta,
            min_hold_rebalances=min_hold,
        )

        train_ok = _feasible(met=met_tr, base=met_tr_base, cagr_tol=scenario.train_cagr_tol, dd_worse=scenario.train_dd_worse)
        val_ok = _feasible(met=met_va, base=met_va_base, cagr_tol=scenario.val_cagr_tol, dd_worse=scenario.val_dd_worse)

        row = {
            "trial": int(i),
            "mix_strength": float(mix_strength),
            "train_cagr": float(met_tr.get("cagr", np.nan)),
            "train_max_drawdown": float(met_tr.get("max_drawdown", np.nan)),
            "train_calmar": float(met_tr.get("calmar", np.nan)),
            "train_trades": int(trades_tr),
            "train_turnover": float(turn_tr),
            "val_cagr": float(met_va.get("cagr", np.nan)),
            "val_max_drawdown": float(met_va.get("max_drawdown", np.nan)),
            "val_calmar": float(met_va.get("calmar", np.nan)),
            "val_trades": int(trades_va),
            "val_turnover": float(turn_va),
            "train_feasible": bool(train_ok),
            "val_feasible": bool(val_ok),
        }
        for reg in regimes:
            ww = w_eff.get(reg, {})
            for f in ors.FEATURES:
                row[f"w_{reg}_{f}"] = float(ww.get(f, 0.0))
        rows.append(row)

        if not (train_ok and val_ok):
            continue

        score = _pick_score(row, scenario.pick_mode)
        better = False
        if scenario.pick_mode == "min_trades":
            if float(score) < float(best_score) - 1e-12:
                better = True
            elif abs(float(score) - float(best_score)) <= 1e-12:
                if float(row.get("val_cagr", -1e18)) > float(best.get("val_cagr", -1e18) if best else -1e18) + 1e-12:
                    better = True
        else:
            if float(score) > float(best_score) + 1e-12:
                better = True
            elif abs(float(score) - float(best_score)) <= 1e-12:
                if int(trades_va) < int(best_trades):
                    better = True
                elif int(trades_va) == int(best_trades) and float(turn_va) < float(best_turn):
                    better = True

        if better:
            best_score = float(score)
            best_trades = int(trades_va)
            best_turn = float(turn_va)
            best = row

    trials_df = pd.DataFrame(rows)
    if trials_df.empty:
        raise RuntimeError("no trials generated")

    if best is None:
        # fallback: pick best val_calmar even if infeasible (方便诊断)
        best = trials_df.sort_values(["val_calmar", "val_trades"], ascending=[False, True]).iloc[0].to_dict()
        best_score = _pick_score(best, scenario.pick_mode)

    # reconstruct best weights_by_regime
    best_weights_by_regime: Dict[str, Dict[str, float]] = {}
    for reg in regimes:
        w = {f: float(best.get(f"w_{reg}_{f}", 0.0)) for f in ors.FEATURES}
        best_weights_by_regime[reg] = ors.normalize_weights(w)

    best_weights_by_decision: Dict[pd.Timestamp, Dict[str, float]] = {}
    for d in all_decision_dates:
        reg = str(reg_by_dec.get(pd.to_datetime(d), "neutral"))
        best_weights_by_decision[pd.to_datetime(d)] = best_weights_by_regime.get(reg, weights_base)

    # evaluate on test + eval window with best
    eq_te, sel_te, met_te, trades_te, turn_te = _simulate_once(
        prep=prep_test,
        eligible_by_decision=elig_test,
        weights_base=weights_base,
        weights_by_decision=best_weights_by_decision,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold,
    )
    eq_ev, sel_ev, met_ev, trades_ev, turn_ev = _simulate_once(
        prep=prep_eval,
        eligible_by_decision=elig_eval,
        weights_base=weights_base,
        weights_by_decision=best_weights_by_decision,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold,
    )
    eq_ev_base, sel_ev_base, met_ev_base, trades_ev_base, turn_ev_base = _simulate_once(
        prep=prep_eval,
        eligible_by_decision=elig_eval,
        weights_base=weights_base,
        weights_by_decision=None,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold,
    )

    # output paths
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_params = str(args.out_params).strip() or f"归档_20260106_稳健版/params/regime_weights/u192_monthly_attack_regime_weights_{ts}.json"
    out_xlsx = str(args.out_xlsx).strip() or f"归档_20260106_稳健版/xlsx/regime_weights/u192_monthly_attack_regime_weights_{ts}.xlsx"
    Path(out_params).parent.mkdir(parents=True, exist_ok=True)
    Path(out_xlsx).parent.mkdir(parents=True, exist_ok=True)

    cfg = {
        "name": "U192-monthly-attack-regime-switching-weights",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "base_params": base_params_path,
        "trades": str(args.trades),
        "processed_dir": str(args.processed_dir),
        "macro": {
            "trend_liquidity": str(args.trend_liquidity),
            "trend_liquidity_kama": str(args.trend_liquidity_kama),
            "kama_low_z": float(args.kama_low_z),
            "kama_high_z": float(args.kama_high_z),
            "kama_slope_days": int(args.kama_slope_days),
            "regime_map": str(args.regime_map),
            "regime_counts": regime_counts.to_dict(orient="records"),
        },
        "mix_strength": float(mix_strength),
        "regimes": regimes,
        "weights_base": weights_base,
        "weights_by_regime": best_weights_by_regime,
        "windows": {
            "train": str(args.train_window),
            "val": str(args.val_window),
            "test": str(args.test_window),
            "eval": str(args.eval_window),
        },
        "candidate_pool": {
            "enabled": bool(cand_enabled),
            "pool_size": int(cand_topk),
            "method": cand_method,
            "min_trades": int(cand_min_trades),
            "max_stale_days": int(cand_max_stale),
            "min_close_obs": int(cand_min_close_obs),
            "effectiveness_rank_weights": {
                "str_mean": float(cand_w_mean),
                "str_tstat": float(cand_w_tstat),
                "str_win": float(cand_w_win),
                "str_n": float(cand_w_n),
            },
        },
        "selection_params": {
            "pool_size": int(pool_size),
            "core_slots": int(core_slots),
            "corr_with_core": bool(corr_with_core),
            "corr_lookback": int(corr_lookback),
            "corr_threshold": float(corr_threshold),
            "buffer": int(buffer),
            "score_keep_delta": float(score_keep_delta),
            "min_hold_rebalances": int(min_hold),
            "smooth_window": int(smooth_window),
        },
        "best_trial": {
            "scenario": scenario.__dict__,
            "best_score": float(best_score),
            "best_row": best,
        },
        "baseline": {
            "train": {"metrics": met_tr_base, "trades": int(trades_tr_base), "turnover": float(turn_tr_base)},
            "val": {"metrics": met_va_base, "trades": int(trades_va_base), "turnover": float(turn_va_base)},
            "test": {"metrics": met_te_base, "trades": int(trades_te_base), "turnover": float(turn_te_base)},
            "eval": {"metrics": met_ev_base, "trades": int(trades_ev_base), "turnover": float(turn_ev_base)},
        },
        "candidate": {
            "test": {"metrics": met_te, "trades": int(trades_te), "turnover": float(turn_te)},
            "eval": {"metrics": met_ev, "trades": int(trades_ev), "turnover": float(turn_ev)},
        },
        "report_xlsx": out_xlsx,
    }
    Path(out_params).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Excel
    summary_rows = [
        ("eval_baseline_cagr", float(met_ev_base.get("cagr", np.nan))),
        ("eval_baseline_max_dd", float(met_ev_base.get("max_drawdown", np.nan))),
        ("eval_baseline_calmar", float(met_ev_base.get("calmar", np.nan))),
        ("eval_baseline_trades", int(trades_ev_base)),
        ("eval_baseline_turnover", float(turn_ev_base)),
        ("eval_candidate_cagr", float(met_ev.get("cagr", np.nan))),
        ("eval_candidate_max_dd", float(met_ev.get("max_drawdown", np.nan))),
        ("eval_candidate_calmar", float(met_ev.get("calmar", np.nan))),
        ("eval_candidate_trades", int(trades_ev)),
        ("eval_candidate_turnover", float(turn_ev)),
    ]
    summary_df = pd.DataFrame(summary_rows, columns=["key", "value"])

    # weights tables
    weights_tables = []
    for reg in regimes:
        dfw = _weights_df(best_weights_by_regime.get(reg, {})).copy()
        dfw.insert(0, "regime", reg)
        weights_tables.append(dfw)
    weights_long = pd.concat(weights_tables, ignore_index=True) if weights_tables else pd.DataFrame(columns=["regime", "feature", "weight"])

    # regime timeline
    reg_timeline = pd.DataFrame({"decision_date": pd.to_datetime(all_decision_dates)})
    reg_timeline["regime"] = reg_timeline["decision_date"].map(lambda d: str(reg_by_dec.get(pd.to_datetime(d), "neutral")))

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        summary_df.to_excel(w, sheet_name="summary", index=False)
        pd.DataFrame([cfg]).T.reset_index().rename(columns={"index": "key", 0: "value"}).to_excel(w, sheet_name="config", index=False)
        regime_counts.to_excel(w, sheet_name="regime_counts", index=False)
        reg_timeline.to_excel(w, sheet_name="regime_timeline", index=False)
        trials_df.to_excel(w, sheet_name="trials", index=False)
        pd.DataFrame([best]).T.reset_index().rename(columns={"index": "key", 0: "value"}).to_excel(w, sheet_name="best", index=False)
        weights_long.to_excel(w, sheet_name="weights_by_regime", index=False)

        eq_tr_base.rename("equity").reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="train_eq_baseline", index=False)
        eq_va_base.rename("equity").reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="val_eq_baseline", index=False)
        eq_te_base.rename("equity").reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="test_eq_baseline", index=False)
        eq_ev_base.rename("equity").reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="eval_eq_baseline", index=False)

        eq_te.rename("equity").reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="test_eq_candidate", index=False)
        eq_ev.rename("equity").reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="eval_eq_candidate", index=False)

        sel_te_base.to_excel(w, sheet_name="test_sel_baseline", index=False)
        sel_te.to_excel(w, sheet_name="test_sel_candidate", index=False)
        sel_ev_base.to_excel(w, sheet_name="eval_sel_baseline", index=False)
        sel_ev.to_excel(w, sheet_name="eval_sel_candidate", index=False)

    print(f"OK params -> {out_params}")
    print(f"OK report -> {out_xlsx}")
    print("eval window:")
    print(
        f"baseline: cagr={float(met_ev_base.get('cagr',np.nan)):.4f} "
        f"dd={float(met_ev_base.get('max_drawdown',np.nan)):.4f} "
        f"calmar={float(met_ev_base.get('calmar',np.nan)):.4f} "
        f"trades={trades_ev_base}"
    )
    print(
        f"candidate: cagr={float(met_ev.get('cagr',np.nan)):.4f} "
        f"dd={float(met_ev.get('max_drawdown',np.nan)):.4f} "
        f"calmar={float(met_ev.get('calmar',np.nan)):.4f} "
        f"trades={trades_ev}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
