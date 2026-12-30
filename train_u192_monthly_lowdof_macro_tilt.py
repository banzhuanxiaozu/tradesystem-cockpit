"""
低自由度：宏观m(t)驱动的“权重倾斜”(tilt) —— 在不引入高自由度的前提下做状态化权重

思路
- 不做“每个状态一套完整权重”（自由度太高易过拟合）
- 只用少量参数对 baseline 权重做可解释的再分配

具体做法
1) 宏观 m(t)：趋势流动性比例×KAMA（build_macro_m_kama_regime），在决策日(asof=period_end)对齐
2) m_eff(t) = 0.5 + λ*(m(t)-0.5)，λ∈[0,1] 控制宏观影响强度
3) 两个倾斜方向（固定、可解释）：
   - trend_vs_eff：在“趋势/动量”与“策略有效性(str_*)”之间再分配
   - liq_vs_risk：在“流动性”与“风险/拥挤”之间再分配
4) 倾斜函数（对每个特征的权重做乘性调整，保持非负）：
   w_t(f) = w_base(f) * exp( (m_eff-0.5) * (beta_te*sign_te(f) + beta_lr*sign_lr(f)) )
   然后 normalize 使和为1

训练/选择（walk-forward）
- grid search：对 (λ, beta_te, beta_lr) 做网格搜索
- 在 train/val 上跑完整轮动回测（MTM），按 scenario 选择最优；test仅评估

输出
- params JSON + Excel（trials/best/weights_by_decision/equity/selection/macro）
"""

from __future__ import annotations

import argparse
import json
import math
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


def _parse_float_list(s: str) -> List[float]:
    out: List[float] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    return out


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


def _make_sign_maps() -> Tuple[Dict[str, int], Dict[str, int], dict]:
    # 固定分组：仅用于“低自由度”倾斜
    trend = {"poshold", "pos50_share", "pos20_share", "pos_flip50", "mom120", "mom20"}
    eff = {"str_mean", "str_tstat", "str_win", "str_n"}
    liq = {"liquidity", "amt_ratio"}
    risk = {"crowding", "vol60"}

    sign_te: Dict[str, int] = {}
    sign_lr: Dict[str, int] = {}
    for f in ors.FEATURES:
        sf = str(f)
        sign_te[sf] = +1 if sf in trend else (-1 if sf in eff else 0)
        sign_lr[sf] = +1 if sf in liq else (-1 if sf in risk else 0)

    meta = {
        "trend_features": sorted(trend),
        "effectiveness_features": sorted(eff),
        "liquidity_features": sorted(liq),
        "risk_features": sorted(risk),
    }
    return sign_te, sign_lr, meta


def _weights_by_decision_from_params(
    *,
    weights_base: Dict[str, float],
    decision_dates: List[pd.Timestamp],
    m_by_decision: pd.Series,
    lam: float,
    beta_te: float,
    beta_lr: float,
    sign_te: Dict[str, int],
    sign_lr: Dict[str, int],
) -> Dict[pd.Timestamp, Dict[str, float]]:
    lam = float(np.clip(float(lam), 0.0, 1.0))
    out: Dict[pd.Timestamp, Dict[str, float]] = {}
    for d in pd.to_datetime(decision_dates):
        m = float(m_by_decision.get(pd.to_datetime(d), np.nan))
        if not np.isfinite(m):
            m = 0.5
        m_eff = float(np.clip(0.5 + lam * (m - 0.5), 0.0, 1.0))
        x = float(m_eff - 0.5)

        ww: Dict[str, float] = {}
        for f, w0 in weights_base.items():
            s = float(beta_te) * float(sign_te.get(f, 0)) + float(beta_lr) * float(sign_lr.get(f, 0))
            # multiply by exp(x*s); if s==0 => unchanged
            ww[str(f)] = float(w0) * float(math.exp(float(x) * float(s)))
        out[pd.to_datetime(d)] = ors.normalize_weights(ww)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="U192 monthly low-DOF macro tilt for weights")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--trend-liquidity", default="总量策略/data/market_indicators/trend_liquidity_ratio_latest.pkl")
    p.add_argument("--trend-liquidity-kama", default="总量策略/data/market_indicators/trend_liquidity_ratio_kama_latest.pkl")

    p.add_argument("--train-window", default="2019-01-01..2021-12-31")
    p.add_argument("--val-window", default="2022-01-01..2023-12-31")
    p.add_argument("--test-window", default="2024-01-01..2025-12-31")
    p.add_argument("--eval-window", default="2022-01-01..2026-01-09")

    p.add_argument("--kama-low-z", type=float, default=-0.8)
    p.add_argument("--kama-high-z", type=float, default=0.8)
    p.add_argument("--kama-slope-days", type=int, default=20)

    p.add_argument("--lambda-grid", default="0,0.2,0.4,0.6")
    p.add_argument("--beta-te-grid", default="0,0.5,1.0,1.5,2.0")
    p.add_argument("--beta-lr-grid", default="0,0.5,1.0")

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

    # candidate pool config (TopK)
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

    # candidate pool eligibility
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

    # macro m
    ratio = tl.load_series(str(args.trend_liquidity))
    kama = tl.load_series(str(args.trend_liquidity_kama))
    m_daily, macro_table = tl.build_macro_m_kama_regime(
        ratio=ratio,
        kama=kama,
        low_z=float(args.kama_low_z),
        high_z=float(args.kama_high_z),
        slope_days=int(args.kama_slope_days),
    )

    all_decision_dates = sorted(
        pd.to_datetime(
            pd.Index(list(set(prep_train.decision_dates) | set(prep_val.decision_dates) | set(prep_test.decision_dates) | set(prep_eval.decision_dates)))
        ).tolist()
    )
    m_by_dec = tl.asof_align(m_daily, all_decision_dates).fillna(0.5).astype(float)

    sign_te, sign_lr, sign_meta = _make_sign_maps()

    # baseline metrics (rotation baseline)
    _, _, met_tr_base, _, _ = _simulate_once(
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
    _, _, met_va_base, _, _ = _simulate_once(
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

    scenario = Scenario(
        name=str(args.scenario),
        description=str(args.scenario),
        train_cagr_tol=float(args.train_cagr_tol),
        train_dd_worse=float(args.train_dd_worse),
        val_cagr_tol=float(args.val_cagr_tol),
        val_dd_worse=float(args.val_dd_worse),
        pick_mode=str(args.scenario),
    )

    lam_list = _parse_float_list(str(args.lambda_grid))
    beta_te_list = _parse_float_list(str(args.beta_te_grid))
    beta_lr_list = _parse_float_list(str(args.beta_lr_grid))

    rows: List[dict] = []
    best: Optional[dict] = None
    best_score = 1e18 if scenario.pick_mode == "min_trades" else -1e18
    best_trades = 10**18
    best_turn = 1e18

    for lam in lam_list:
        for beta_te in beta_te_list:
            for beta_lr in beta_lr_list:
                weights_by_dec = _weights_by_decision_from_params(
                    weights_base=weights_base,
                    decision_dates=all_decision_dates,
                    m_by_decision=m_by_dec,
                    lam=float(lam),
                    beta_te=float(beta_te),
                    beta_lr=float(beta_lr),
                    sign_te=sign_te,
                    sign_lr=sign_lr,
                )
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

                train_ok = _feasible(
                    met=met_tr,
                    base=met_tr_base,
                    cagr_tol=scenario.train_cagr_tol,
                    dd_worse=scenario.train_dd_worse,
                )
                val_ok = _feasible(
                    met=met_va,
                    base=met_va_base,
                    cagr_tol=scenario.val_cagr_tol,
                    dd_worse=scenario.val_dd_worse,
                )

                row = {
                    "lambda": float(lam),
                    "beta_te": float(beta_te),
                    "beta_lr": float(beta_lr),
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
                rows.append(row)

                if not (train_ok and val_ok):
                    continue

                score = _pick_score(row, scenario.pick_mode)
                better = False
                if scenario.pick_mode == "min_trades":
                    # minimize trades, tie-break higher val_cagr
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
        # diagnostic fallback: best val_calmar ignoring feasibility
        best = trials_df.sort_values(["val_calmar", "val_trades"], ascending=[False, True]).iloc[0].to_dict()
        best_score = float(_pick_score(best, scenario.pick_mode))

    # final best weights_by_decision + eval/test
    best_weights_by_dec = _weights_by_decision_from_params(
        weights_base=weights_base,
        decision_dates=all_decision_dates,
        m_by_decision=m_by_dec,
        lam=float(best["lambda"]),
        beta_te=float(best["beta_te"]),
        beta_lr=float(best["beta_lr"]),
        sign_te=sign_te,
        sign_lr=sign_lr,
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
    eq_ev, sel_ev, met_ev, trades_ev, turn_ev = _simulate_once(
        prep=prep_eval,
        eligible_by_decision=elig_eval,
        weights_base=weights_base,
        weights_by_decision=best_weights_by_dec,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold,
    )
    eq_te, sel_te, met_te, trades_te, turn_te = _simulate_once(
        prep=prep_test,
        eligible_by_decision=elig_test,
        weights_base=weights_base,
        weights_by_decision=best_weights_by_dec,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold,
    )

    # export
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_params = str(args.out_params).strip() or f"归档_20260106_稳健版/params/lowdof_tilt/u192_monthly_attack_lowdof_tilt_{ts}.json"
    out_xlsx = str(args.out_xlsx).strip() or f"归档_20260106_稳健版/xlsx/lowdof_tilt/u192_monthly_attack_lowdof_tilt_{ts}.xlsx"
    Path(out_params).parent.mkdir(parents=True, exist_ok=True)
    Path(out_xlsx).parent.mkdir(parents=True, exist_ok=True)

    weights_by_dec_df = pd.DataFrame(
        [
            {"decision_date": pd.to_datetime(d), **{f"w_{k}": float(w.get(k, 0.0)) for k in ors.FEATURES}}
            for d, w in sorted(best_weights_by_dec.items(), key=lambda x: x[0])
        ]
    )

    cfg = {
        "name": "U192-monthly-attack-lowdof-macro-tilt",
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
        },
        "tilt": {
            "lambda": float(best["lambda"]),
            "beta_te": float(best["beta_te"]),
            "beta_lr": float(best["beta_lr"]),
            "sign_meta": sign_meta,
        },
        "windows": {
            "train": str(args.train_window),
            "val": str(args.val_window),
            "test": str(args.test_window),
            "eval": str(args.eval_window),
        },
        "scenario": scenario.__dict__,
        "best_score": float(best_score),
        "best_row": best,
        "baseline_eval": {"metrics": met_ev_base, "trades": int(trades_ev_base), "turnover": float(turn_ev_base)},
        "candidate_eval": {"metrics": met_ev, "trades": int(trades_ev), "turnover": float(turn_ev)},
        "candidate_test": {"metrics": met_te, "trades": int(trades_te), "turnover": float(turn_te)},
        "report_xlsx": out_xlsx,
    }
    Path(out_params).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = pd.DataFrame(
        [
            ("eval_baseline_cagr", float(met_ev_base.get("cagr", np.nan))),
            ("eval_baseline_max_dd", float(met_ev_base.get("max_drawdown", np.nan))),
            ("eval_baseline_calmar", float(met_ev_base.get("calmar", np.nan))),
            ("eval_baseline_trades", int(trades_ev_base)),
            ("eval_candidate_cagr", float(met_ev.get("cagr", np.nan))),
            ("eval_candidate_max_dd", float(met_ev.get("max_drawdown", np.nan))),
            ("eval_candidate_calmar", float(met_ev.get("calmar", np.nan))),
            ("eval_candidate_trades", int(trades_ev)),
        ],
        columns=["key", "value"],
    )

    mt = pd.DataFrame({"decision_date": pd.to_datetime(all_decision_dates)})
    mt["m"] = mt["decision_date"].map(lambda d: float(m_by_dec.get(pd.to_datetime(d), np.nan)))
    mt["m_eff"] = mt["decision_date"].map(
        lambda d: float(np.clip(0.5 + float(best["lambda"]) * (float(m_by_dec.get(pd.to_datetime(d), 0.5)) - 0.5), 0.0, 1.0))
    )

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="summary", index=False)
        pd.DataFrame([cfg]).T.reset_index().rename(columns={"index": "key", 0: "value"}).to_excel(w, sheet_name="config", index=False)
        trials_df.to_excel(w, sheet_name="trials", index=False)
        pd.DataFrame([best]).T.reset_index().rename(columns={"index": "key", 0: "value"}).to_excel(w, sheet_name="best", index=False)
        weights_by_dec_df.to_excel(w, sheet_name="weights_by_decision", index=False)
        mt.to_excel(w, sheet_name="macro_m", index=False)

        eq_ev_base.rename("equity").reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="eval_eq_baseline", index=False)
        eq_ev.rename("equity").reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="eval_eq_candidate", index=False)
        eq_te.rename("equity").reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="test_eq_candidate", index=False)

        sel_ev_base.to_excel(w, sheet_name="eval_sel_baseline", index=False)
        sel_ev.to_excel(w, sheet_name="eval_sel_candidate", index=False)
        sel_te.to_excel(w, sheet_name="test_sel_candidate", index=False)

    print(f"OK params -> {out_params}")
    print(f"OK report -> {out_xlsx}")
    print(
        f"eval baseline: cagr={float(met_ev_base.get('cagr',np.nan)):.4f} dd={float(met_ev_base.get('max_drawdown',np.nan)):.4f} calmar={float(met_ev_base.get('calmar',np.nan)):.4f} "
        f"| candidate: cagr={float(met_ev.get('cagr',np.nan)):.4f} dd={float(met_ev.get('max_drawdown',np.nan)):.4f} calmar={float(met_ev.get('calmar',np.nan)):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

