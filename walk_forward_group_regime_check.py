"""
Walk-forward（组因子 + 市场Regime门控）

动机（对应“11个线性权重缺少市场逻辑”的问题）：
- 将 11 个单因子压缩为 3 组（Trend / FlowRisk / Edge），降低自由度；
- 用可解释的市场Regime（risk_on / risk_off / transition）对“组权重”做门控；
- 在训练窗只搜索“各Regime的组权重”，测试窗冻结后做OOS验证。

口径：
- 不改原策略信号：交易仍来自交易明细 buy/sell
- MTM盯市：用于最大回撤/回撤修复等风控指标
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf


GROUPS: Dict[str, List[str]] = {
    "trend": ["poshold", "mom120", "mom20"],
    # flow + risk（注意：crowding/vol60 在 rank 时已按方向做“越低越好”的反转）
    "flow_risk": ["liquidity", "amt_ratio", "crowding", "vol60"],
    # 由历史已实现交易滚动统计得到（卖出日<决策日），无前视
    "edge": ["str_mean", "str_tstat", "str_win", "str_n"],
}

REGIMES = ["risk_on", "transition", "risk_off"]
MODEL_GROUP = "group"
MODEL_HIER = "hier"
FEATURES = list(ors.FEATURES)


@dataclass(frozen=True)
class Scenario:
    name: str
    pick_mode: str  # "min_trades" | "max_cagr"
    cagr_tol: float
    dd_worse: float
    max_trades: int


def _normalize_positive(weights: Dict[str, float]) -> Dict[str, float]:
    w = {k: max(0.0, float(v)) for k, v in weights.items()}
    s = float(sum(w.values()))
    if s <= 0:
        return {k: 0.0 for k in w}
    return {k: float(v) / s for k, v in w.items()}


def _load_market_df(processed_dir: str, market_code: str) -> pd.DataFrame:
    path = ors.find_indicator_file(processed_dir, market_code)
    df = pd.read_csv(path, usecols=["date", "close"], encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    close = df["close"]
    ret = close.pct_change()
    df["ma120"] = close.rolling(120, min_periods=60).mean()
    df["mom20"] = close.pct_change(20)
    df["mom120"] = close.pct_change(120)
    df["vol60"] = ret.rolling(60, min_periods=30).std()
    return df


def _regime_of_market(mkt: pd.DataFrame, asof: pd.Timestamp) -> str:
    d = ors.last_available(mkt, asof)
    if d is None:
        return "transition"
    row = mkt.loc[d]
    close = float(row.get("close", np.nan))
    ma120 = float(row.get("ma120", np.nan))
    mom20 = float(row.get("mom20", np.nan))

    if np.isfinite(close) and np.isfinite(ma120) and np.isfinite(mom20):
        if close > ma120 and mom20 > 0:
            return "risk_on"
        if close < ma120 and mom20 < 0:
            return "risk_off"
    return "transition"


def build_regime_by_decision(
    processed_dir: str,
    market_code: str,
    decision_dates: List[pd.Timestamp],
) -> Tuple[Dict[pd.Timestamp, str], pd.DataFrame]:
    mkt = _load_market_df(processed_dir, market_code)
    mapping = {pd.to_datetime(d): _regime_of_market(mkt, pd.to_datetime(d)) for d in decision_dates}
    return mapping, mkt


def build_group_scores_by_decision(
    ranked_by_decision: Dict[pd.Timestamp, pd.DataFrame],
    universe: List[str],
) -> Dict[pd.Timestamp, pd.DataFrame]:
    out: Dict[pd.Timestamp, pd.DataFrame] = {}
    for d, ranked in ranked_by_decision.items():
        r = ranked.reindex(universe)
        g = pd.DataFrame(index=r.index)
        for gname, cols in GROUPS.items():
            use_cols = [c for c in cols if c in r.columns]
            if not use_cols:
                g[gname] = 0.5
            else:
                g[gname] = r[use_cols].mean(axis=1, skipna=True).fillna(0.5)
        out[pd.to_datetime(d)] = g
    return out


def _final_score_df(group_scores: pd.DataFrame, group_weights: Dict[str, float]) -> pd.DataFrame:
    w = _normalize_positive({k: float(group_weights.get(k, 0.0)) for k in GROUPS.keys()})
    if float(sum(w.values())) <= 0:
        return pd.DataFrame({"score": pd.Series(0.5, index=group_scores.index, dtype=float)})

    score = pd.Series(0.0, index=group_scores.index, dtype=float)
    for gname, gw in w.items():
        if gw <= 0:
            continue
        score = score + float(gw) * pd.to_numeric(group_scores.get(gname, 0.5), errors="coerce").fillna(0.5)
    score = score.clip(lower=0.0, upper=1.0)
    return pd.DataFrame({"score": score})


def build_ranked_score_by_decision(
    group_by_decision: Dict[pd.Timestamp, pd.DataFrame],
    regime_by_decision: Dict[pd.Timestamp, str],
    weights_by_regime: Dict[str, Dict[str, float]],
) -> Dict[pd.Timestamp, pd.DataFrame]:
    out: Dict[pd.Timestamp, pd.DataFrame] = {}
    for d, gdf in group_by_decision.items():
        reg = str(regime_by_decision.get(pd.to_datetime(d), "transition"))
        w = weights_by_regime.get(reg) or weights_by_regime.get("transition") or {}
        out[pd.to_datetime(d)] = _final_score_df(gdf, w)
    return out


def sample_weights_by_regime(
    rng: np.random.Generator,
    *,
    alpha: float,
    shrink_to_equal: float,
    regime_mix: float,
) -> Dict[str, Dict[str, float]]:
    groups = list(GROUPS.keys())
    prior = {g: 1.0 / len(groups) for g in groups}
    out: Dict[str, Dict[str, float]] = {}
    lam = float(np.clip(float(shrink_to_equal), 0.0, 1.0))
    mix = float(np.clip(float(regime_mix), 0.0, 1.0))

    raw_g = rng.dirichlet([float(alpha)] * len(groups))
    w_global = {g: float(v) for g, v in zip(groups, raw_g)}
    if lam > 0:
        w_global = {g: (1.0 - lam) * float(w_global[g]) + lam * float(prior[g]) for g in groups}
    w_global = _normalize_positive(w_global)

    for reg in REGIMES:
        raw = rng.dirichlet([float(alpha)] * len(groups))
        w = {g: float(v) for g, v in zip(groups, raw)}
        if lam > 0:
            w = {g: (1.0 - lam) * float(w[g]) + lam * float(prior[g]) for g in groups}
        w = _normalize_positive(w)
        # 约束：各regime围绕全局权重轻微偏移（mix=0 => 无regime差异）
        w_mix = {g: (1.0 - mix) * float(w_global[g]) + mix * float(w[g]) for g in groups}
        out[reg] = _normalize_positive(w_mix)
    return out


def _weights_to_row(weights_by_regime: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    row: Dict[str, float] = {}
    for reg in REGIMES:
        w = weights_by_regime.get(reg, {})
        for g in GROUPS.keys():
            row[f"w_{reg}_{g}"] = float(w.get(g, 0.0))
    return row


def _combine_feature_weights(
    within_by_group: Dict[str, Dict[str, float]],
    group_by_regime: Dict[str, Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for reg in REGIMES:
        gw = group_by_regime.get(reg, {})
        fw: Dict[str, float] = {}
        for gname, feats in GROUPS.items():
            g_weight = float(gw.get(gname, 0.0))
            within = within_by_group.get(gname, {})
            for f in feats:
                fw[f] = fw.get(f, 0.0) + g_weight * float(within.get(f, 0.0))
        out[reg] = _normalize_positive(fw)
    return out


def _flatten_hier_weights(
    within_by_group: Dict[str, Dict[str, float]],
    group_by_regime: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    row: Dict[str, float] = {}
    for gname, feats in GROUPS.items():
        w = within_by_group.get(gname, {})
        for f in feats:
            row[f"w_within_{gname}_{f}"] = float(w.get(f, 0.0))
    for reg in REGIMES:
        gw = group_by_regime.get(reg, {})
        for gname in GROUPS.keys():
            row[f"w_{reg}_{gname}"] = float(gw.get(gname, 0.0))
    return row


def sample_hierarchical_weights(
    rng: np.random.Generator,
    *,
    alpha_within: float,
    alpha_group: float,
    shrink_to_equal: float,
    regime_mix: float,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    groups = list(GROUPS.keys())
    lam = float(np.clip(float(shrink_to_equal), 0.0, 1.0))
    mix = float(np.clip(float(regime_mix), 0.0, 1.0))

    within_by_group: Dict[str, Dict[str, float]] = {}
    for gname, feats in GROUPS.items():
        raw = rng.dirichlet([float(alpha_within)] * len(feats))
        w = {f: float(v) for f, v in zip(feats, raw)}
        if lam > 0:
            u = 1.0 / len(feats)
            w = {f: (1.0 - lam) * float(w[f]) + lam * u for f in feats}
        within_by_group[gname] = _normalize_positive(w)

    raw_g = rng.dirichlet([float(alpha_group)] * len(groups))
    w_global = {g: float(v) for g, v in zip(groups, raw_g)}
    if lam > 0:
        u = 1.0 / len(groups)
        w_global = {g: (1.0 - lam) * float(w_global[g]) + lam * u for g in groups}
    w_global = _normalize_positive(w_global)

    group_by_regime: Dict[str, Dict[str, float]] = {}
    for reg in REGIMES:
        raw = rng.dirichlet([float(alpha_group)] * len(groups))
        w = {g: float(v) for g, v in zip(groups, raw)}
        if lam > 0:
            u = 1.0 / len(groups)
            w = {g: (1.0 - lam) * float(w[g]) + lam * u for g in groups}
        w = _normalize_positive(w)
        w_mix = {g: (1.0 - mix) * float(w_global[g]) + mix * float(w[g]) for g in groups}
        group_by_regime[reg] = _normalize_positive(w_mix)

    return within_by_group, group_by_regime


def build_ranked_score_by_decision_hier(
    ranked_by_decision: Dict[pd.Timestamp, pd.DataFrame],
    regime_by_decision: Dict[pd.Timestamp, str],
    feature_weights_by_regime: Dict[str, Dict[str, float]],
    universe: List[str],
) -> Dict[pd.Timestamp, pd.DataFrame]:
    out: Dict[pd.Timestamp, pd.DataFrame] = {}
    for d, ranked in ranked_by_decision.items():
        reg = str(regime_by_decision.get(pd.to_datetime(d), "transition"))
        w = feature_weights_by_regime.get(reg) or feature_weights_by_regime.get("transition") or {}
        r = ranked.reindex(universe).reindex(columns=FEATURES).astype(float)
        scores = ors.weighted_score(r, {k: float(v) for k, v in w.items()})
        s = pd.Series(scores, dtype=float).reindex(universe)
        out[pd.to_datetime(d)] = pd.DataFrame({"score": s})
    return out


def simulate_one(
    prep: wf.WindowPrep,
    *,
    ranked_score_by_decision: Dict[pd.Timestamp, pd.DataFrame],
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float], int, float, pd.Series]:
    eq, sel, met, executed, turnover, trades_by_year = ors.simulate_periodic_pool_mtm(
        trades=prep.trades_eval,
        indicators=prep.indicators,
        trading_dates=prep.calendar,
        rebalance_dates=prep.rebalance_dates,
        universe=prep.universe,
        pool_size=int(pool_size),
        weights={"score": 1.0},
        corr_lookback=int(corr_lookback),
        corr_threshold=float(corr_threshold),
        buffer=int(buffer),
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        ranked_by_rebalance=ranked_score_by_decision,
        corr_by_rebalance=prep.corr_by_decision,
        eligible_by_rebalance=prep.eligible_by_decision,
        core_codes=[],
        core_slots=int(core_slots),
        corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
    )
    return eq, sel, met, int(executed), float(turnover), trades_by_year


def simulate_fixed4(
    prep: wf.WindowPrep,
    *,
    fixed4: List[str],
) -> Tuple[pd.DataFrame, Dict[str, float], int]:
    eq, met, trades = ors.simulate_baseline_all_mtm(
        trades=prep.trades_eval,
        trading_dates=prep.calendar,
        universe=[str(c) for c in fixed4],
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
    )
    return eq, met, int(trades)


def search_on_train(
    prep: wf.WindowPrep,
    *,
    group_by_decision: Dict[pd.Timestamp, pd.DataFrame],
    regime_by_decision: Dict[pd.Timestamp, str],
    fixed4_metrics: Dict[str, float],
    scenario: Scenario,
    trials: int,
    alpha: float,
    shrink_to_equal: float,
    regime_mix: float,
    seed: int,
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
) -> Tuple[Dict[str, Dict[str, float]], pd.DataFrame, int]:
    rng = np.random.default_rng(int(seed))

    base_cagr = float(fixed4_metrics.get("cagr", np.nan))
    base_dd = float(fixed4_metrics.get("max_drawdown", np.nan))

    rows = []
    for i in range(int(trials)):
        w_by_reg = sample_weights_by_regime(
            rng, alpha=float(alpha), shrink_to_equal=float(shrink_to_equal), regime_mix=float(regime_mix)
        )
        ranked_score = build_ranked_score_by_decision(group_by_decision, regime_by_decision, w_by_reg)
        _, _, met, executed, turnover, _ = simulate_one(
            prep,
            ranked_score_by_decision=ranked_score,
            pool_size=int(pool_size),
            core_slots=int(core_slots),
            corr_with_core=bool(corr_with_core),
            corr_lookback=int(corr_lookback),
            corr_threshold=float(corr_threshold),
            buffer=int(buffer),
        )
        rows.append(
            {
                "trial": int(i),
                "trades": int(executed),
                "turnover_per_rebalance": float(turnover),
                "cagr": float(met.get("cagr", np.nan)),
                "max_drawdown": float(met.get("max_drawdown", np.nan)),
                "calmar": float(met.get("calmar", np.nan)),
                "ulcer_index": float(met.get("ulcer_index", np.nan)),
                "max_tuw_days": float(met.get("max_tuw_days", np.nan)),
                "recovery_days_from_trough": float(met.get("recovery_days_from_trough", np.nan))
                if pd.notna(met.get("recovery_days_from_trough", np.nan))
                else np.nan,
                "cagr_diff_vs_fixed4": float(met.get("cagr", np.nan)) - base_cagr if np.isfinite(base_cagr) else np.nan,
                "dd_diff_vs_fixed4": float(met.get("max_drawdown", np.nan)) - base_dd if np.isfinite(base_dd) else np.nan,
                **_weights_to_row(w_by_reg),
            }
        )

    results = pd.DataFrame(rows)
    results = results[np.isfinite(results["cagr"]) & np.isfinite(results["max_drawdown"])].copy()
    results = results.sort_values(["cagr", "trades"], ascending=[False, True]).reset_index(drop=True)

    feasible = results.copy()
    if np.isfinite(base_cagr):
        feasible = feasible[feasible["cagr"] >= base_cagr - float(scenario.cagr_tol)].copy()
    if np.isfinite(base_dd):
        feasible = feasible[feasible["max_drawdown"] >= base_dd - float(scenario.dd_worse)].copy()
    if int(scenario.max_trades) > 0:
        feasible2 = feasible[feasible["trades"] <= int(scenario.max_trades)].copy()
        if not feasible2.empty:
            feasible = feasible2

    if feasible.empty:
        pick = results.iloc[0]
    else:
        if scenario.pick_mode == "max_cagr":
            pick = feasible.sort_values(["cagr", "trades"], ascending=[False, True]).iloc[0]
        else:
            pick = feasible.sort_values(["trades", "cagr"], ascending=[True, False]).iloc[0]

    best_trial = int(pick["trial"])
    best = results[results["trial"] == best_trial].iloc[0]

    weights_by_regime: Dict[str, Dict[str, float]] = {}
    for reg in REGIMES:
        w = {g: float(best.get(f"w_{reg}_{g}", 0.0)) for g in GROUPS.keys()}
        weights_by_regime[reg] = _normalize_positive(w)

    return weights_by_regime, results, best_trial


def search_on_train_hier(
    prep: wf.WindowPrep,
    *,
    regime_by_decision: Dict[pd.Timestamp, str],
    fixed4_metrics: Dict[str, float],
    scenario: Scenario,
    trials: int,
    alpha_within: float,
    alpha_group: float,
    shrink_to_equal: float,
    regime_mix: float,
    seed: int,
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
) -> Tuple[Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]], pd.DataFrame, int]:
    rng = np.random.default_rng(int(seed))

    base_cagr = float(fixed4_metrics.get("cagr", np.nan))
    base_dd = float(fixed4_metrics.get("max_drawdown", np.nan))

    rows = []
    for i in range(int(trials)):
        within, group_by_reg = sample_hierarchical_weights(
            rng,
            alpha_within=float(alpha_within),
            alpha_group=float(alpha_group),
            shrink_to_equal=float(shrink_to_equal),
            regime_mix=float(regime_mix),
        )
        feat_by_reg = _combine_feature_weights(within, group_by_reg)
        ranked_score = build_ranked_score_by_decision_hier(
            prep.ranked_by_decision, regime_by_decision, feat_by_reg, universe=prep.universe
        )
        _, _, met, executed, turnover, _ = simulate_one(
            prep,
            ranked_score_by_decision=ranked_score,
            pool_size=int(pool_size),
            core_slots=int(core_slots),
            corr_with_core=bool(corr_with_core),
            corr_lookback=int(corr_lookback),
            corr_threshold=float(corr_threshold),
            buffer=int(buffer),
        )
        rows.append(
            {
                "trial": int(i),
                "trades": int(executed),
                "turnover_per_rebalance": float(turnover),
                "cagr": float(met.get("cagr", np.nan)),
                "max_drawdown": float(met.get("max_drawdown", np.nan)),
                "calmar": float(met.get("calmar", np.nan)),
                "ulcer_index": float(met.get("ulcer_index", np.nan)),
                "max_tuw_days": float(met.get("max_tuw_days", np.nan)),
                "recovery_days_from_trough": float(met.get("recovery_days_from_trough", np.nan))
                if pd.notna(met.get("recovery_days_from_trough", np.nan))
                else np.nan,
                "cagr_diff_vs_fixed4": float(met.get("cagr", np.nan)) - base_cagr if np.isfinite(base_cagr) else np.nan,
                "dd_diff_vs_fixed4": float(met.get("max_drawdown", np.nan)) - base_dd if np.isfinite(base_dd) else np.nan,
                **_flatten_hier_weights(within, group_by_reg),
            }
        )

    results = pd.DataFrame(rows)
    results = results[np.isfinite(results["cagr"]) & np.isfinite(results["max_drawdown"])].copy()
    results = results.sort_values(["cagr", "trades"], ascending=[False, True]).reset_index(drop=True)

    feasible = results.copy()
    if np.isfinite(base_cagr):
        feasible = feasible[feasible["cagr"] >= base_cagr - float(scenario.cagr_tol)].copy()
    if np.isfinite(base_dd):
        feasible = feasible[feasible["max_drawdown"] >= base_dd - float(scenario.dd_worse)].copy()
    if int(scenario.max_trades) > 0:
        feasible2 = feasible[feasible["trades"] <= int(scenario.max_trades)].copy()
        if not feasible2.empty:
            feasible = feasible2

    if feasible.empty:
        pick = results.iloc[0]
    else:
        if scenario.pick_mode == "max_cagr":
            pick = feasible.sort_values(["cagr", "trades"], ascending=[False, True]).iloc[0]
        else:
            pick = feasible.sort_values(["trades", "cagr"], ascending=[True, False]).iloc[0]

    best_trial = int(pick["trial"])
    best = results[results["trial"] == best_trial].iloc[0]

    within_best: Dict[str, Dict[str, float]] = {}
    for gname, feats in GROUPS.items():
        w = {f: float(best.get(f"w_within_{gname}_{f}", 0.0)) for f in feats}
        within_best[gname] = _normalize_positive(w)

    group_best: Dict[str, Dict[str, float]] = {}
    for reg in REGIMES:
        w = {g: float(best.get(f"w_{reg}_{g}", 0.0)) for g in GROUPS.keys()}
        group_best[reg] = _normalize_positive(w)

    return (within_best, group_best), results, best_trial


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", default="交易明细_20260103_211114.xlsx")
    parser.add_argument("--processed-dir", default="指数策略/processed_data")
    parser.add_argument("--universe-xlsx", default="")
    parser.add_argument("--universe-sheet", default=ors.DEFAULT_CLASSIFICATION_SHEET)
    parser.add_argument("--universe-expect-min", type=float, default=0.7)
    parser.add_argument("--universe-sig", default="有效")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default="2025-12-31")
    parser.add_argument("--frequency", default="quarterly", choices=["quarterly", "monthly"])
    parser.add_argument("--rebalance-timing", default="period_end", choices=["period_start", "period_end"])
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--core-slots", type=int, default=3)
    parser.add_argument("--corr-with-core", action="store_true")
    parser.add_argument("--smooth", type=int, default=20)
    parser.add_argument("--corr-lookback", type=int, default=250)
    parser.add_argument("--corr-threshold", type=float, default=0.95)
    parser.add_argument("--buffer", type=int, default=2)
    parser.add_argument("--str-lookback-days", type=int, default=504)
    parser.add_argument("--str-shrink-k", type=float, default=10.0)
    parser.add_argument("--str-min-trades", type=int, default=5)
    parser.add_argument("--elig-min-trades", type=int, default=0)
    parser.add_argument("--poshold-source", default="position_opt_hold", choices=["position_opt_hold", "position_hold"])
    parser.add_argument("--position-hold-threshold", type=float, default=50.0)
    parser.add_argument("--market-code", default="000300")
    parser.add_argument("--model", default=MODEL_HIER, choices=[MODEL_HIER, MODEL_GROUP], help="评分模型：hier=层级组权重；group=组均值")
    parser.add_argument("--trials", type=int, default=1500)
    parser.add_argument("--alpha", type=float, default=1.5, help="group模型：组权重Dirichlet alpha")
    parser.add_argument("--alpha-within", type=float, default=1.2, help="hier模型：组内权重Dirichlet alpha")
    parser.add_argument("--alpha-group", type=float, default=1.2, help="hier模型：组间权重Dirichlet alpha")
    parser.add_argument("--shrink", type=float, default=0.25)
    parser.add_argument("--regime-mix", type=float, default=0.25, help="Regime差异强度（0=各regime同权重，1=完全独立）")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cagr-tol", type=float, default=0.0)
    parser.add_argument("--dd-worse", type=float, default=0.03)
    parser.add_argument("--max-trades", type=int, default=0)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    exclude = [c.strip() for c in str(args.exclude).split(",") if c.strip()]
    if str(args.universe_xlsx).strip():
        universe = ors.load_universe_from_effectiveness_xlsx(
            str(args.universe_xlsx),
            sheet=str(args.universe_sheet),
            expect_min=float(args.universe_expect_min),
            sig_label=str(args.universe_sig),
        )
    else:
        universe = list(ors.UNIVERSE_14)
    universe = [c for c in universe if c not in set(exclude)]
    if len(universe) < int(args.pool_size):
        raise ValueError(f"universe({len(universe)}) < pool-size({args.pool_size})")

    fixed4 = ["980017", "H30182", "931079", "000941"]
    missing_fixed = [c for c in fixed4 if c not in set(universe)]
    if missing_fixed:
        raise ValueError(f"fixed4 不在 universe 内: {missing_fixed}")

    trades_all = ors.load_trades(str(args.trades), universe=universe)
    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(args.smooth),
        poshold_source=str(args.poshold_source),
        position_hold_threshold=float(args.position_hold_threshold),
    )

    train_start = pd.to_datetime(str(args.train_start))
    train_end = pd.to_datetime(str(args.train_end))
    test_start = pd.to_datetime(str(args.test_start))
    test_end = pd.to_datetime(str(args.test_end))

    prep_train = wf.prepare_window(
        trades_all_global=trades_all,
        indicators=indicators,
        universe=universe,
        start_cut=train_start,
        end_cut=train_end,
        frequency=str(args.frequency),
        rebalance_timing=str(args.rebalance_timing),
        corr_lookback=int(args.corr_lookback),
        smooth_window=int(args.smooth),
        str_lookback_days=int(args.str_lookback_days),
        str_shrink_k=float(args.str_shrink_k),
        str_min_trades=int(args.str_min_trades),
        elig_min_trades=int(args.elig_min_trades),
    )
    prep_test = wf.prepare_window(
        trades_all_global=trades_all,
        indicators=indicators,
        universe=universe,
        start_cut=test_start,
        end_cut=test_end,
        frequency=str(args.frequency),
        rebalance_timing=str(args.rebalance_timing),
        corr_lookback=int(args.corr_lookback),
        smooth_window=int(args.smooth),
        str_lookback_days=int(args.str_lookback_days),
        str_shrink_k=float(args.str_shrink_k),
        str_min_trades=int(args.str_min_trades),
        elig_min_trades=int(args.elig_min_trades),
    )

    fixed4_eq_train, fixed4_met_train, fixed4_tr_train = simulate_fixed4(prep_train, fixed4=fixed4)
    fixed4_eq_test, fixed4_met_test, fixed4_tr_test = simulate_fixed4(prep_test, fixed4=fixed4)

    all_decision_dates = sorted(
        pd.to_datetime(pd.Index(prep_train.decision_dates + prep_test.decision_dates).unique()).tolist()
    )
    regime_by_decision_all, market_df = build_regime_by_decision(
        processed_dir=str(args.processed_dir), market_code=str(args.market_code), decision_dates=all_decision_dates
    )
    regime_by_train = {d: regime_by_decision_all[d] for d in prep_train.decision_dates}
    regime_by_test = {d: regime_by_decision_all[d] for d in prep_test.decision_dates}

    group_by_train = build_group_scores_by_decision(prep_train.ranked_by_decision, universe)
    group_by_test = build_group_scores_by_decision(prep_test.ranked_by_decision, universe)

    scenarios = [
        Scenario(name="min_trades", pick_mode="min_trades", cagr_tol=float(args.cagr_tol), dd_worse=float(args.dd_worse), max_trades=0),
        Scenario(name="no_sac_cagr", pick_mode="max_cagr", cagr_tol=float(args.cagr_tol), dd_worse=float(args.dd_worse), max_trades=int(args.max_trades)),
    ]

    summary_rows = []
    weights_rows = []

    # baseline：U14全做（来自prepare_window）
    for prep, tag in [(prep_train, "train"), (prep_test, "test")]:
        summary_rows.append(
            {
                "scenario": "baseline_u14_all",
                "window": tag,
                "cagr": float(prep.base_metrics.get("cagr", np.nan)),
                "max_drawdown": float(prep.base_metrics.get("max_drawdown", np.nan)),
                "calmar": float(prep.base_metrics.get("calmar", np.nan)),
                "max_tuw_days": float(prep.base_metrics.get("max_tuw_days", np.nan)),
                "recovery_days_from_trough": float(prep.base_metrics.get("recovery_days_from_trough", np.nan)),
                "trades": int(prep.base_trades),
                "turnover_per_rebalance": np.nan,
            }
        )

    # baseline：fixed4
    summary_rows.append(
        {
            "scenario": "fixed4",
            "window": "train",
            "cagr": float(fixed4_met_train.get("cagr", np.nan)),
            "max_drawdown": float(fixed4_met_train.get("max_drawdown", np.nan)),
            "calmar": float(fixed4_met_train.get("calmar", np.nan)),
            "max_tuw_days": float(fixed4_met_train.get("max_tuw_days", np.nan)),
            "recovery_days_from_trough": float(fixed4_met_train.get("recovery_days_from_trough", np.nan)),
            "trades": int(fixed4_tr_train),
            "turnover_per_rebalance": np.nan,
        }
    )
    summary_rows.append(
        {
            "scenario": "fixed4",
            "window": "test",
            "cagr": float(fixed4_met_test.get("cagr", np.nan)),
            "max_drawdown": float(fixed4_met_test.get("max_drawdown", np.nan)),
            "calmar": float(fixed4_met_test.get("calmar", np.nan)),
            "max_tuw_days": float(fixed4_met_test.get("max_tuw_days", np.nan)),
            "recovery_days_from_trough": float(fixed4_met_test.get("recovery_days_from_trough", np.nan)),
            "trades": int(fixed4_tr_test),
            "turnover_per_rebalance": np.nan,
        }
    )

    equity_sheets: Dict[str, pd.DataFrame] = {
        "u14_train_equity": prep_train.base_equity,
        "u14_test_equity": prep_test.base_equity,
        "fixed4_train_equity": fixed4_eq_train,
        "fixed4_test_equity": fixed4_eq_test,
    }
    selection_sheets: Dict[str, pd.DataFrame] = {}
    misc_sheets: Dict[str, pd.DataFrame] = {}

    for sc in scenarios:
        if str(args.model) == MODEL_GROUP:
            best_w_by_regime, train_results, best_trial = search_on_train(
                prep_train,
                group_by_decision=group_by_train,
                regime_by_decision=regime_by_train,
                fixed4_metrics=fixed4_met_train,
                scenario=sc,
                trials=int(args.trials),
                alpha=float(args.alpha),
                shrink_to_equal=float(args.shrink),
                regime_mix=float(args.regime_mix),
                seed=int(args.seed),
                pool_size=int(args.pool_size),
                core_slots=int(args.core_slots),
                corr_with_core=bool(args.corr_with_core),
                corr_lookback=int(args.corr_lookback),
                corr_threshold=float(args.corr_threshold),
                buffer=int(args.buffer),
            )
            ranked_train = build_ranked_score_by_decision(group_by_train, regime_by_train, best_w_by_regime)
            ranked_test = build_ranked_score_by_decision(group_by_test, regime_by_test, best_w_by_regime)
            weights_rows.append({"scenario": sc.name, "best_trial": best_trial, **_weights_to_row(best_w_by_regime)})
        else:
            (within_best, group_best), train_results, best_trial = search_on_train_hier(
                prep_train,
                regime_by_decision=regime_by_train,
                fixed4_metrics=fixed4_met_train,
                scenario=sc,
                trials=int(args.trials),
                alpha_within=float(args.alpha_within),
                alpha_group=float(args.alpha_group),
                shrink_to_equal=float(args.shrink),
                regime_mix=float(args.regime_mix),
                seed=int(args.seed),
                pool_size=int(args.pool_size),
                core_slots=int(args.core_slots),
                corr_with_core=bool(args.corr_with_core),
                corr_lookback=int(args.corr_lookback),
                corr_threshold=float(args.corr_threshold),
                buffer=int(args.buffer),
            )
            feat_by_reg = _combine_feature_weights(within_best, group_best)
            ranked_train = build_ranked_score_by_decision_hier(
                prep_train.ranked_by_decision, regime_by_train, feat_by_reg, universe=universe
            )
            ranked_test = build_ranked_score_by_decision_hier(
                prep_test.ranked_by_decision, regime_by_test, feat_by_reg, universe=universe
            )
            weights_rows.append({"scenario": sc.name, "best_trial": best_trial, **_flatten_hier_weights(within_best, group_best)})

        train_eq, train_sel, train_met, train_exec, train_turnover, train_by_year = simulate_one(
            prep_train,
            ranked_score_by_decision=ranked_train,
            pool_size=int(args.pool_size),
            core_slots=int(args.core_slots),
            corr_with_core=bool(args.corr_with_core),
            corr_lookback=int(args.corr_lookback),
            corr_threshold=float(args.corr_threshold),
            buffer=int(args.buffer),
        )

        test_eq, test_sel, test_met, test_exec, test_turnover, test_by_year = simulate_one(
            prep_test,
            ranked_score_by_decision=ranked_test,
            pool_size=int(args.pool_size),
            core_slots=int(args.core_slots),
            corr_with_core=bool(args.corr_with_core),
            corr_lookback=int(args.corr_lookback),
            corr_threshold=float(args.corr_threshold),
            buffer=int(args.buffer),
        )

        for tag, met, exec_cnt, turnover in [
            ("train", train_met, train_exec, train_turnover),
            ("test", test_met, test_exec, test_turnover),
        ]:
            summary_rows.append(
                {
                    "scenario": sc.name,
                    "window": tag,
                    "cagr": float(met.get("cagr", np.nan)),
                    "max_drawdown": float(met.get("max_drawdown", np.nan)),
                    "calmar": float(met.get("calmar", np.nan)),
                    "max_tuw_days": float(met.get("max_tuw_days", np.nan)),
                    "recovery_days_from_trough": float(met.get("recovery_days_from_trough", np.nan)),
                    "trades": int(exec_cnt),
                    "turnover_per_rebalance": float(turnover),
                }
            )

        equity_sheets[f"{sc.name}_train_equity"] = train_eq
        equity_sheets[f"{sc.name}_test_equity"] = test_eq
        selection_sheets[f"{sc.name}_train_sel"] = train_sel
        selection_sheets[f"{sc.name}_test_sel"] = test_sel
        misc_sheets[f"{sc.name}_train_trades_by_year"] = train_by_year.rename("trades").reset_index().rename(columns={"index": "year"})
        misc_sheets[f"{sc.name}_test_trades_by_year"] = test_by_year.rename("trades").reset_index().rename(columns={"index": "year"})
        misc_sheets[f"{sc.name}_train_search_top200"] = train_results.head(200)

    summary = pd.DataFrame(summary_rows)
    weights_df = pd.DataFrame(weights_rows)

    # 衍生：相对 fixed4 的差异
    fixed_train = summary[(summary["scenario"] == "fixed4") & (summary["window"] == "train")].iloc[0]
    fixed_test = summary[(summary["scenario"] == "fixed4") & (summary["window"] == "test")].iloc[0]
    for idx, r in summary.iterrows():
        if r["scenario"] == "fixed4":
            summary.loc[idx, "cagr_diff_vs_fixed4"] = 0.0
            summary.loc[idx, "dd_diff_vs_fixed4"] = 0.0
            summary.loc[idx, "trades_diff_vs_fixed4"] = 0.0
            continue
        base = fixed_train if r["window"] == "train" else fixed_test
        summary.loc[idx, "cagr_diff_vs_fixed4"] = float(r["cagr"]) - float(base["cagr"])
        summary.loc[idx, "dd_diff_vs_fixed4"] = float(r["max_drawdown"]) - float(base["max_drawdown"])
        summary.loc[idx, "trades_diff_vs_fixed4"] = float(r["trades"]) - float(base["trades"])

    # regime统计（用于解释）
    reg_df = pd.DataFrame([{"decision_date": d, "regime": regime_by_decision_all.get(d, "transition")} for d in all_decision_dates])
    misc_sheets["decision_regimes"] = reg_df.sort_values("decision_date")
    misc_sheets["regime_counts"] = reg_df["regime"].value_counts().rename_axis("regime").reset_index(name="count")

    config = {
        "universe": ",".join(universe),
        "fixed4": ",".join(fixed4),
        "groups": str(GROUPS),
        "market_code": str(args.market_code),
        "model": str(args.model),
        "frequency": str(args.frequency),
        "rebalance_timing": str(args.rebalance_timing),
        "pool_size": int(args.pool_size),
        "core_slots": int(args.core_slots),
        "corr_threshold": float(args.corr_threshold),
        "buffer": int(args.buffer),
        "trials": int(args.trials),
        "alpha": float(args.alpha),
        "alpha_within": float(args.alpha_within),
        "alpha_group": float(args.alpha_group),
        "shrink": float(args.shrink),
        "regime_mix": float(args.regime_mix),
        "train": f"{train_start.date()}..{train_end.date()}",
        "test": f"{test_start.date()}..{test_end.date()}",
    }
    config_df = pd.DataFrame(list(config.items()), columns=["key", "value"])

    output_path = str(args.output).strip()
    if not output_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"walk_forward_group_regime_U14_{args.rebalance_timing}_{ts}.xlsx"

    market_sheet = f"market_{str(args.market_code)}"
    with pd.ExcelWriter(output_path) as w:
        config_df.to_excel(w, sheet_name="config", index=False)
        summary.to_excel(w, sheet_name="summary", index=False)
        weights_df.to_excel(w, sheet_name="weights", index=False)
        market_df.reset_index().to_excel(w, sheet_name=market_sheet[:31], index=False)
        for name, df in equity_sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
        for name, df in selection_sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
        for name, df in misc_sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)

    print("\n=== Walk-forward: 组因子+Regime门控 ===")
    print(
        f"train={config['train']}  test={config['test']}  freq={config['frequency']} timing={config['rebalance_timing']}  "
        f"pool={config['pool_size']} core_slots={config['core_slots']} corr={config['corr_threshold']} buffer={config['buffer']}"
    )
    show = summary[summary["scenario"].isin(["fixed4", "baseline_u14_all", "min_trades", "no_sac_cagr"])].copy()
    print(show[["scenario", "window", "cagr", "max_drawdown", "trades", "cagr_diff_vs_fixed4", "dd_diff_vs_fixed4"]].to_string(index=False))
    print(f"\n已保存: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
