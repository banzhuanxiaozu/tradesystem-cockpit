"""
训练 U192（月度、period_end）的“非线性打分器”（GBDT）用于轮动选池。

目标（按用户确认的推荐路径）：
- 先用树模型替代“14因子线性加权”，学习非线性与交互项
- 严格 PIT：特征使用 <= decision_date；label 使用下一期区间（未来）收益，仅用于训练监督

样本构造（每期×每指数）：
- decision_date: 周期末收盘（用于产生下期池子）
- rebalance_date: 下期首个交易日（组合开始生效）
- label_end_date: 下期周期末收盘（即下一期 decision_date）
- X: 当期横截面rank特征（默认 14个：optimize_rotation_score.FEATURES）
- y: 该指数“从 rebalance_date 起始空仓”到 label_end_date 的单指数策略MTM收益
     （只允许在区间内开仓；跨期未平仓用收盘价盯市）

输出：
- 模型：joblib (`.joblib`)
- 训练/验证摘要：Excel（含超参搜索结果、特征重要性、val top4 质量指标）
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf
from sweep_u192_monthly_regime_gate import _load_universe_and_names, _merge_eligibility


def _parse_window(s: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    s = str(s).strip()
    if ".." not in s:
        raise ValueError("window must be like YYYY-MM-DD..YYYY-MM-DD")
    a, b = s.split("..", 1)
    return pd.to_datetime(a.strip()), pd.to_datetime(b.strip())


def _simulate_flat_start_return(
    *,
    code: str,
    start_idx: int,
    end_idx: int,
    close: np.ndarray,
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
) -> float:
    """
    单指数、从 start_idx 起始空仓，允许在区间内开仓；到 end_idx 以 MTM 计价的收益（equity_end-1）。

    口径与 optimize_rotation_score.simulate_baseline_all_mtm / simulate_periodic_pool_mtm 一致：
    - 开仓当日用 close 作为 entry_price
    - 未到 sell_idx：按 close/entry_close 盯市
    - 到 sell_idx：按 factor（来自交易明细最终收益率）结算
    """
    code = str(code)
    start_idx = int(start_idx)
    end_idx = int(end_idx)
    if start_idx > end_idx:
        return np.nan

    equity = 1.0
    open_sell_idx: Optional[int] = None
    open_factor: Optional[float] = None
    open_entry_price: Optional[float] = None
    open_entry_value: Optional[float] = None

    for t_idx in range(start_idx, end_idx + 1):
        # MTM update + close
        if open_sell_idx is not None:
            if t_idx < int(open_sell_idx):
                px = float(close[t_idx])
                if np.isfinite(px) and open_entry_price and open_entry_value:
                    equity = float(open_entry_value) * px / float(open_entry_price)
            elif t_idx == int(open_sell_idx):
                if open_entry_value is not None and open_factor is not None:
                    equity = float(open_entry_value) * float(open_factor)
                open_sell_idx = None
                open_factor = None
                open_entry_price = None
                open_entry_value = None

        # open (only if flat)
        if open_sell_idx is None:
            tinfo = trade_lookup_idx.get((code, int(t_idx)))
            if tinfo is None:
                continue
            sell_idx, factor = tinfo
            px0 = float(close[t_idx])
            if not np.isfinite(px0) or px0 <= 0:
                continue
            open_sell_idx = int(sell_idx)
            open_factor = float(factor)
            open_entry_price = float(px0)
            open_entry_value = float(equity)

    return float(equity - 1.0)


def _build_dataset(
    *,
    prep: wf.WindowPrep,
    eligible_by_decision: Dict[pd.Timestamp, set[str]],
    features: List[str],
    window: Tuple[pd.Timestamp, pd.Timestamp],
) -> pd.DataFrame:
    start_cut, end_cut = window
    rebalance_dates = [pd.to_datetime(d) for d in prep.rebalance_dates]
    rows: List[Dict[str, object]] = []

    for i in range(len(rebalance_dates) - 1):
        rebalance_date = rebalance_dates[i]
        next_rebalance_date = rebalance_dates[i + 1]
        decision_date = pd.to_datetime(prep.rebalance_map.get(rebalance_date))
        label_end_date = pd.to_datetime(prep.rebalance_map.get(next_rebalance_date))
        if pd.isna(decision_date) or pd.isna(label_end_date):
            continue
        if decision_date < start_cut or label_end_date > end_cut:
            continue
        ranked = prep.ranked_by_decision.get(decision_date)
        if ranked is None or ranked.empty:
            continue

        eligible = eligible_by_decision.get(decision_date) or set(prep.universe)
        if not eligible:
            continue

        s_idx = prep.date_to_idx.get(pd.to_datetime(rebalance_date))
        e_idx = prep.date_to_idx.get(pd.to_datetime(label_end_date))
        if s_idx is None or e_idx is None:
            continue

        for code in sorted([str(c) for c in eligible if str(c).strip()]):
            if code not in prep.close_matrix:
                continue
            feat_row = {"code": code, "decision_date": decision_date, "rebalance_date": rebalance_date, "label_end_date": label_end_date}
            for f in features:
                v = np.nan
                try:
                    v = float(ranked.at[code, f]) if (f in ranked.columns and code in ranked.index) else np.nan
                except Exception:
                    v = np.nan
                feat_row[str(f)] = v
            y = _simulate_flat_start_return(
                code=code,
                start_idx=int(s_idx),
                end_idx=int(e_idx),
                close=prep.close_matrix[code],
                trade_lookup_idx=prep.trade_lookup_idx,
            )
            feat_row["y"] = float(y) if np.isfinite(float(y)) else np.nan
            rows.append(feat_row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["decision_date"] = pd.to_datetime(df["decision_date"])
    df["rebalance_date"] = pd.to_datetime(df["rebalance_date"])
    df["label_end_date"] = pd.to_datetime(df["label_end_date"])
    df = df.sort_values(["decision_date", "code"]).reset_index(drop=True)
    return df


def _val_topk_metric(df: pd.DataFrame, *, topk: int = 4) -> Dict[str, float]:
    """
    用于超参选择的轻量指标（不跑完整组合回测）：
    - 每个 decision_date 取 y_pred TopK 的 y_true 均值
    - 再对所有 decision_date 求均值
    """
    if df.empty:
        return {"avg_topk_y": np.nan, "pos_ratio": np.nan, "n_periods": 0}
    rows = []
    for d, g in df.groupby("decision_date"):
        g2 = g.dropna(subset=["y", "y_pred"]).copy()
        if g2.empty:
            continue
        g2 = g2.sort_values("y_pred", ascending=False).head(int(topk))
        rows.append({"decision_date": pd.to_datetime(d), "topk_mean_y": float(g2["y"].mean())})
    if not rows:
        return {"avg_topk_y": np.nan, "pos_ratio": np.nan, "n_periods": 0}
    t = pd.DataFrame(rows)
    avg = float(t["topk_mean_y"].mean())
    pos_ratio = float((t["topk_mean_y"] > 0).mean())
    return {"avg_topk_y": avg, "pos_ratio": pos_ratio, "n_periods": int(len(t))}


def _dedupe_keep_order(xs: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in xs:
        s = str(x).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _build_feature_set(feature_set: str, *, extra_features: str = "") -> Tuple[List[str], List[str]]:
    """
    Returns:
      indicator_features: used by snapshot_features (non-str_)
      model_features: used by sklearn model (includes str_*)
    """
    base_model = list(ors.FEATURES)
    base_ind = [f for f in base_model if not str(f).startswith("str_")]
    str_feats = [f for f in base_model if str(f).startswith("str_")]

    if str(feature_set).strip() in {"base14", "base"}:
        ind = base_ind
        model = base_ind + str_feats
    elif str(feature_set).strip() in {"expanded", "x"}:
        extra_ind = [
            # relative strength vs HS300
            "rs_mom120",
            "rs_mom20",
            # trend strength / direction
            "ADX",
            "ADX_CHANGE",
            "DMP",
            "DMN",
            "ATR",
            "BASICTREND",
            "BASICTREND_SHORT",
            "TREND_STATE",
            # pullback / breakout / price-vs-MA context
            "MA30_RATIO",
            "回踩MA30",
            "趋势动量回踩",
            "PULLBACK_SIGNAL",
            "PULLBACK_250",
            "HIGH_250_PULLBACK",
            "NEW_HIGH_200",
            "NEW_HIGH_250",
            # micro structure proxies
            "AO",
            "AO上行",
            "AO持续天数",
            "STOCK_NATURE",
            "NATURE_RATIO",
        ]
        ind = base_ind + extra_ind
        model = ind + str_feats
    else:
        raise ValueError("feature_set must be base14/expanded")

    if str(extra_features).strip():
        ind = ind + [s.strip() for s in str(extra_features).split(",") if s.strip()]
        model = ind + str_feats

    ind = _dedupe_keep_order(ind)
    model = _dedupe_keep_order(model)

    # hard guard: never allow FUTURE_* into model features
    model = [f for f in model if not str(f).startswith("FUTURE_")]
    ind = [f for f in ind if not str(f).startswith("FUTURE_")]
    return ind, model


def _build_scores_by_decision(
    *,
    prep: wf.WindowPrep,
    elig_by_decision: Dict[pd.Timestamp, set[str]],
    model: object,
    model_features: List[str],
) -> Dict[pd.Timestamp, Dict[str, float]]:
    scores_by_decision: Dict[pd.Timestamp, Dict[str, float]] = {}
    for d in prep.decision_dates:
        d = pd.to_datetime(d)
        ranked = prep.ranked_by_decision.get(d)
        if ranked is None or ranked.empty:
            continue
        codes = sorted([str(c) for c in (elig_by_decision.get(d) or set(prep.universe)) if str(c).strip()])
        if not codes:
            continue
        X = ranked.reindex(codes).copy()
        for f in model_features:
            if f not in X.columns:
                X[str(f)] = np.nan
        X = X[model_features]
        y_pred = model.predict(X)
        scores = {str(c): float(v) for c, v in zip(codes, y_pred) if np.isfinite(float(v))}
        if scores:
            scores_by_decision[d] = scores
    return scores_by_decision


def _simulate_on_window(
    *,
    prep: wf.WindowPrep,
    elig_by_decision: Dict[pd.Timestamp, set[str]],
    scores_by_decision: Optional[Dict[pd.Timestamp, Dict[str, float]]],
    base_weights: Dict[str, float],
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    score_keep_delta: float,
    min_hold_rebalances: int,
) -> Tuple[Dict[str, float], int, float, pd.DataFrame]:
    eq_df, sel_df, metrics, trades, turnover, _ = ors.simulate_periodic_pool_mtm(
        trades=prep.trades_eval,
        indicators=prep.indicators,
        trading_dates=prep.calendar,
        rebalance_dates=prep.rebalance_dates,
        universe=prep.universe,
        pool_size=int(pool_size),
        weights=base_weights,
        corr_lookback=int(corr_lookback),
        corr_threshold=float(corr_threshold),
        buffer=int(buffer),
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        scores_by_rebalance=scores_by_decision,
        ranked_by_rebalance=prep.ranked_by_decision,
        corr_by_rebalance=prep.corr_by_decision,
        eligible_by_rebalance=elig_by_decision,
        core_codes=[],
        core_slots=int(core_slots),
        corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(score_keep_delta),
        min_hold_rebalances=int(min_hold_rebalances),
    )
    return metrics, int(trades), float(turnover), eq_df


@dataclass(frozen=True)
class Trial:
    max_depth: int
    learning_rate: float
    max_iter: int
    min_samples_leaf: int
    l2_regularization: float


def _sample_trials(seed: int, n: int) -> List[Trial]:
    rng = np.random.default_rng(int(seed))
    max_depth = [2, 3, 4, 5]
    learning_rate = [0.03, 0.05, 0.08, 0.1]
    max_iter = [200, 400, 600]
    min_samples_leaf = [20, 50, 100]
    l2 = [0.0, 0.1, 1.0]
    out: List[Trial] = []
    for _ in range(int(n)):
        out.append(
            Trial(
                max_depth=int(rng.choice(max_depth)),
                learning_rate=float(rng.choice(learning_rate)),
                max_iter=int(rng.choice(max_iter)),
                min_samples_leaf=int(rng.choice(min_samples_leaf)),
                l2_regularization=float(rng.choice(l2)),
            )
        )
    # dedupe
    uniq = list(dict.fromkeys(out))
    return uniq


def main() -> int:
    p = argparse.ArgumentParser(description="Train U192 monthly GBDT score model (non-linear rotation scorer)")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--frequency", default="monthly", choices=["monthly"])
    p.add_argument("--rebalance-timing", default="period_end", choices=["period_end"])

    p.add_argument("--train-window", default="2016-01-01..2021-12-31")
    p.add_argument("--val-window", default="2022-01-01..2023-12-31")
    p.add_argument("--test-window", default="2024-01-01..2025-12-31")
    p.add_argument("--full-window", default="2016-01-01..2026-01-09")

    p.add_argument("--trials", type=int, default=24, help="随机采样超参组合数量（val用top4质量指标选择）")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--topk", type=int, default=4)
    p.add_argument("--feature-set", default="base14", choices=["base14", "expanded"])
    p.add_argument("--extra-features", default="", help="额外加入的特征列（逗号分隔；严格禁止 FUTURE_*）")

    p.add_argument("--out-model", default="")
    p.add_argument("--out-config", default="")
    p.add_argument("--out-xlsx", default="")
    p.add_argument("--export-dataset", action="store_true")
    p.add_argument("--out-dataset", default="")
    args = p.parse_args()

    train_start, train_end = _parse_window(str(args.train_window))
    val_start, val_end = _parse_window(str(args.val_window))
    test_start, test_end = _parse_window(str(args.test_window))
    full_start, full_end = _parse_window(str(args.full_window))

    base_params_path = str(args.base_params)
    base = json.loads(Path(base_params_path).read_text(encoding="utf-8"))
    sel = base.get("selection") or {}
    pool_size = int(base.get("pool_size", 4))
    core_slots = int(sel.get("core_slots", 0))
    corr_with_core = bool(sel.get("corr_with_core", True))
    corr_lookback = int(sel.get("corr_lookback", 120))
    corr_threshold = float(sel.get("corr_threshold", 0.95))
    buffer_base = int(sel.get("buffer", 6))
    delta_base = float(sel.get("score_keep_delta", 0.0))
    min_hold_base = int(sel.get("min_hold_rebalances", 0))
    smooth_window = int(sel.get("smooth_window", 20))

    strat = sel.get("strategy_features", {}) if isinstance(sel.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 1095))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    # candidate pool (same as baseline params)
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

    indicator_features, model_features = _build_feature_set(str(args.feature_set), extra_features=str(args.extra_features))

    # data
    universe, code_to_name = _load_universe_and_names(str(args.trades))
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    indicators = ors.load_indicators(str(args.processed_dir), universe, extra_cols=indicator_features)
    ors.add_derived_features(indicators, smooth_window=int(smooth_window), poshold_source="position_opt_hold", position_hold_threshold=50.0)

    prep_full = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        indicator_features=indicator_features,
        start_cut=full_start,
        end_cut=full_end,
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
        indicator_features=indicator_features,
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
        indicator_features=indicator_features,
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

    # build candidate eligibility (TopK pool)
    if cand_method == "effectiveness":
        cand = ors.build_effectiveness_topk_eligibility_by_rebalance(
            indicators=prep_full.indicators,
            strat_feats_by_rebalance=prep_full.strat_feats_by_decision,
            universe=prep_full.universe,
            topk=int(cand_topk),
            min_trades=int(cand_min_trades),
            min_expect=float(cp.get("min_expect", 0.007)),
            min_tstat=float(cp.get("min_tstat", 2.0)),
            max_stale_days=int(cand_max_stale),
            min_close_obs=int(cand_min_close_obs),
        )
    elif cand_method == "hybrid_eff_mom":
        cand = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
            indicators=prep_full.indicators,
            ranked_by_rebalance=prep_full.ranked_by_decision,
            universe=prep_full.universe,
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
            indicators=prep_full.indicators,
            strat_feats_by_rebalance=prep_full.strat_feats_by_decision,
            universe=prep_full.universe,
            topk=int(cand_topk),
            min_trades=int(cand_min_trades),
            w_mean=float(cand_w_mean),
            w_tstat=float(cand_w_tstat),
            w_win=float(cand_w_win),
            w_n=float(cand_w_n),
            max_stale_days=int(cand_max_stale),
            min_close_obs=int(cand_min_close_obs),
        )

    eligible_full = _merge_eligibility(base=prep_full.eligible_by_decision, extra=cand, min_needed=int(pool_size))
    eligible_val = _merge_eligibility(base=prep_val.eligible_by_decision, extra=cand, min_needed=int(pool_size))
    eligible_test = _merge_eligibility(base=prep_test.eligible_by_decision, extra=cand, min_needed=int(pool_size))

    ds = _build_dataset(prep=prep_full, eligible_by_decision=eligible_full, features=model_features, window=(full_start, full_end))
    if ds.empty:
        raise RuntimeError("dataset is empty")
    ds = ds.dropna(subset=["y"]).copy()

    # split (avoid leakage: require label_end_date within window)
    train = ds[(ds["decision_date"] >= train_start) & (ds["label_end_date"] <= train_end)].copy()
    val = ds[(ds["decision_date"] >= val_start) & (ds["label_end_date"] <= val_end)].copy()
    test = ds[(ds["decision_date"] >= test_start) & (ds["label_end_date"] <= test_end)].copy()
    if train.empty or val.empty:
        raise RuntimeError(f"train({len(train)}) or val({len(val)}) empty; check windows")

    X_train = train[model_features]
    y_train = train["y"].astype(float)
    X_val = val[model_features]

    trials = _sample_trials(seed=int(args.seed), n=int(args.trials))
    rows = []
    best = None
    best_score = -1e18
    best_trades = 10**18
    best_turnover = 1e18

    # baseline metrics for reference
    base_weights = sel.get("weights") or {}
    base_weights = ors.normalize_weights({str(k): float(v) for k, v in base_weights.items()})
    val_base_metrics, val_base_trades, val_base_turn, _ = _simulate_on_window(
        prep=prep_val,
        elig_by_decision=eligible_val,
        scores_by_decision=None,
        base_weights=base_weights,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        corr_with_core=bool(corr_with_core),
        corr_lookback=int(corr_lookback),
        corr_threshold=float(corr_threshold),
        buffer=int(buffer_base),
        score_keep_delta=float(delta_base),
        min_hold_rebalances=int(min_hold_base),
    )

    for t in trials:
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=float(t.learning_rate),
            max_iter=int(t.max_iter),
            max_depth=int(t.max_depth),
            min_samples_leaf=int(t.min_samples_leaf),
            l2_regularization=float(t.l2_regularization),
            random_state=int(args.seed),
        )
        model.fit(X_train, y_train)

        scores_val = _build_scores_by_decision(
            prep=prep_val,
            elig_by_decision=eligible_val,
            model=model,
            model_features=model_features,
        )
        val_metrics, val_trades, val_turnover, _ = _simulate_on_window(
            prep=prep_val,
            elig_by_decision=eligible_val,
            scores_by_decision=scores_val,
            base_weights=base_weights,
            pool_size=int(pool_size),
            core_slots=int(core_slots),
            corr_with_core=bool(corr_with_core),
            corr_lookback=int(corr_lookback),
            corr_threshold=float(corr_threshold),
            buffer=int(buffer_base),
            score_keep_delta=float(delta_base),
            min_hold_rebalances=int(min_hold_base),
        )
        score = float(val_metrics.get("calmar", np.nan))
        row = {
            "max_depth": int(t.max_depth),
            "learning_rate": float(t.learning_rate),
            "max_iter": int(t.max_iter),
            "min_samples_leaf": int(t.min_samples_leaf),
            "l2_regularization": float(t.l2_regularization),
            "val_cagr": float(val_metrics.get("cagr", np.nan)),
            "val_max_drawdown": float(val_metrics.get("max_drawdown", np.nan)),
            "val_calmar": float(val_metrics.get("calmar", np.nan)),
            "val_trades": int(val_trades),
            "val_turnover": float(val_turnover),
        }
        rows.append(row)
        if not np.isfinite(score):
            continue
        better = False
        if float(score) > float(best_score) + 1e-12:
            better = True
        elif abs(float(score) - float(best_score)) <= 1e-12:
            if int(val_trades) < int(best_trades):
                better = True
            elif int(val_trades) == int(best_trades) and float(val_turnover) < float(best_turnover):
                better = True
        if better:
            best_score = float(score)
            best_trades = int(val_trades)
            best_turnover = float(val_turnover)
            best = row

    if best is None:
        raise RuntimeError("no valid trial")

    # retrain on train+val with best params
    trainval = pd.concat([train, val], ignore_index=True)
    X_tv = trainval[model_features]
    y_tv = trainval["y"].astype(float)
    final = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=float(best["learning_rate"]),
        max_iter=int(best["max_iter"]),
        max_depth=int(best["max_depth"]),
        min_samples_leaf=int(best["min_samples_leaf"]),
        l2_regularization=float(best["l2_regularization"]),
        random_state=int(args.seed),
    )
    final.fit(X_tv, y_tv)

    # quick OOS sanity (test window) for the chosen hyperparams
    scores_test = _build_scores_by_decision(
        prep=prep_test,
        elig_by_decision=eligible_test,
        model=final,
        model_features=model_features,
    )
    test_base_metrics, test_base_trades, test_base_turn, _ = _simulate_on_window(
        prep=prep_test,
        elig_by_decision=eligible_test,
        scores_by_decision=None,
        base_weights=base_weights,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        corr_with_core=bool(corr_with_core),
        corr_lookback=int(corr_lookback),
        corr_threshold=float(corr_threshold),
        buffer=int(buffer_base),
        score_keep_delta=float(delta_base),
        min_hold_rebalances=int(min_hold_base),
    )
    test_metrics, test_trades, test_turnover, _ = _simulate_on_window(
        prep=prep_test,
        elig_by_decision=eligible_test,
        scores_by_decision=scores_test,
        base_weights=base_weights,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        corr_with_core=bool(corr_with_core),
        corr_lookback=int(corr_lookback),
        corr_threshold=float(corr_threshold),
        buffer=int(buffer_base),
        score_keep_delta=float(delta_base),
        min_hold_rebalances=int(min_hold_base),
    )

    # feature importances (permutation-free fallback: use sklearn's feature_importances_ if available)
    fi = []
    if hasattr(final, "feature_importances_"):
        imp = getattr(final, "feature_importances_")
        if imp is not None:
            for f, v in zip(features, list(imp)):
                fi.append({"feature": str(f), "importance": float(v)})
    fi_df = pd.DataFrame(fi).sort_values("importance", ascending=False) if fi else pd.DataFrame(columns=["feature", "importance"])

    # output paths
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_model = str(args.out_model).strip() or f"归档_20260106_稳健版/params/ml_gbdt/u192_attack_gbdt_{ts}.joblib"
    out_cfg = str(args.out_config).strip() or f"归档_20260106_稳健版/params/ml_gbdt/u192_attack_gbdt_{ts}.json"
    out_xlsx = str(args.out_xlsx).strip() or f"归档_20260106_稳健版/xlsx/ml_gbdt/train_u192_attack_gbdt_{ts}.xlsx"
    Path(out_model).parent.mkdir(parents=True, exist_ok=True)
    Path(out_cfg).parent.mkdir(parents=True, exist_ok=True)
    Path(out_xlsx).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": final,
            "features": model_features,
            "label": {
                "type": "flat_start_strategy_mtm_return",
                "description": "from rebalance_date (flat) to next decision_date (MTM) using trade_lookup_idx + close_matrix",
            },
            "windows": {
                "train": str(args.train_window),
                "val": str(args.val_window),
                "test": str(args.test_window),
                "full": str(args.full_window),
            },
        },
        out_model,
    )

    cfg = {
        "name": "U192-monthly-attack-GBDT-score-model",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "base_params": base_params_path,
        "trades": str(args.trades),
        "processed_dir": str(args.processed_dir),
        "feature_set": str(args.feature_set),
        "features": model_features,
        "indicator_features": indicator_features,
        "label": "flat-start single-index strategy MTM return",
        "candidate_pool": {
            "method": cand_method,
            "topk": int(cand_topk),
            "min_trades": int(cand_min_trades),
            "max_stale_days": int(cand_max_stale),
            "min_close_obs": int(cand_min_close_obs),
            "effectiveness_rank_weights": {
                "str_mean": cand_w_mean,
                "str_tstat": cand_w_tstat,
                "str_win": cand_w_win,
                "str_n": cand_w_n,
            },
        },
        "best_params": best,
        "selection_metric": {"val_calmar": float(best_score), "objective": "simulate_periodic_pool_mtm(val_window)"},
        "model_path": out_model,
        "report_xlsx": out_xlsx,
        "val_baseline": {"cagr": float(val_base_metrics.get("cagr", np.nan)), "max_drawdown": float(val_base_metrics.get("max_drawdown", np.nan)), "calmar": float(val_base_metrics.get("calmar", np.nan)), "trades": int(val_base_trades), "turnover": float(val_base_turn)},
        "test_baseline": {"cagr": float(test_base_metrics.get("cagr", np.nan)), "max_drawdown": float(test_base_metrics.get("max_drawdown", np.nan)), "calmar": float(test_base_metrics.get("calmar", np.nan)), "trades": int(test_base_trades), "turnover": float(test_base_turn)},
        "test_candidate": {"cagr": float(test_metrics.get("cagr", np.nan)), "max_drawdown": float(test_metrics.get("max_drawdown", np.nan)), "calmar": float(test_metrics.get("calmar", np.nan)), "trades": int(test_trades), "turnover": float(test_turnover)},
    }
    Path(out_cfg).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    trials_df = pd.DataFrame(rows).sort_values(["val_calmar", "val_trades", "val_turnover"], ascending=[False, True, True])
    split_info = pd.DataFrame(
        [
            ("train_rows", int(len(train))),
            ("val_rows", int(len(val))),
            ("test_rows", int(len(test))),
            ("train_periods", int(train["decision_date"].nunique())),
            ("val_periods", int(val["decision_date"].nunique())),
            ("test_periods", int(test["decision_date"].nunique())),
        ],
        columns=["key", "value"],
    )
    best_df = pd.DataFrame([best])

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        pd.DataFrame([cfg]).T.reset_index().rename(columns={"index": "key", 0: "value"}).to_excel(w, sheet_name="config", index=False)
        split_info.to_excel(w, sheet_name="split", index=False)
        trials_df.to_excel(w, sheet_name="trials", index=False)
        best_df.to_excel(w, sheet_name="best", index=False)
        fi_df.to_excel(w, sheet_name="feature_importance", index=False)

    if bool(args.export_dataset):
        out_ds = str(args.out_dataset).strip() or f"归档_20260106_稳健版/misc/u192_attack_ml_dataset_{ts}.parquet"
        Path(out_ds).parent.mkdir(parents=True, exist_ok=True)
        ds.to_parquet(out_ds, index=False)

    print(f"OK model -> {out_model}")
    print(f"OK config -> {out_cfg}")
    print(f"OK report -> {out_xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
