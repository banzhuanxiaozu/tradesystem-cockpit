"""
严格滚动 Walk-Forward（按年滚动）评估：train=5y / val=1y / test=1y

用途（回答“有没有严格滚动？”）：
- 每个 test 年，只使用其之前的 train/val 数据：
  1) 在 train 窗内训练（随机搜索）14 因子线性权重（仅用 train，不用 val，避免 val 被重复使用）
  2) 用 train+val 的稳健指标（robust_calmar=min(train_calmar, val_calmar)）在候选规则集合中选出
     “进攻/防守（或更多）”的参数组合
  3) 在 test 年做 OOS 评估
- 最终把每年的 OOS 规则拼接成一条“可交易”的净值曲线（不强制年末平仓，MTM 盯市）

说明：
- 底层买卖信号来自交易明细（POSITION 策略生成的 buy/sell 事件）；轮动层只决定“允许出击的指数池”
- 候选池使用 effectiveness_rank TopK（基于已实现交易滚动特征 str_*，无未来信息）
- 费用假设：交易明细 factor 已包含（建议使用 *_fee1bp*.xlsx）
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf


@dataclass(frozen=True)
class Rule:
    name: str
    core_slots: int
    corr_threshold: float
    corr_with_core: bool
    buffer: int
    score_keep_delta: float
    min_hold_rebalances: int


def _d(s: str) -> pd.Timestamp:
    return pd.to_datetime(s)


def _year_start(y: int) -> pd.Timestamp:
    return pd.Timestamp(year=int(y), month=1, day=1)


def _year_end(y: int) -> pd.Timestamp:
    return pd.Timestamp(year=int(y), month=12, day=31)


def _safe_year_end(y: int, data_end: pd.Timestamp) -> pd.Timestamp:
    return min(_year_end(y), pd.to_datetime(data_end))


def _load_trades_dates(trades_xlsx: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    df = pd.read_excel(trades_xlsx, usecols=["买入日期", "卖出日期"])
    buy = pd.to_datetime(df["买入日期"], errors="coerce").dropna()
    sell = pd.to_datetime(df["卖出日期"], errors="coerce").dropna()
    if buy.empty or sell.empty:
        raise RuntimeError("交易明细缺少买入/卖出日期")
    return buy.min(), sell.max()


def _load_universe_from_trades(trades_xlsx: str) -> List[str]:
    df = pd.read_excel(trades_xlsx, usecols=["指数代码"])
    codes = df["指数代码"].dropna().map(ors.normalize_index_code)
    codes = [c for c in codes.astype(str).tolist() if str(c).strip()]
    return sorted(dict.fromkeys(codes))


def _build_candidate_pool(
    *,
    prep: wf.WindowPrep,
    candidate_pool_cfg: dict,
) -> Dict[pd.Timestamp, set[str]]:
    if not isinstance(candidate_pool_cfg, dict) or not bool(candidate_pool_cfg.get("enabled", True)):
        return {}

    method = str(candidate_pool_cfg.get("method", "effectiveness_rank")).strip()
    topk = int(candidate_pool_cfg.get("pool_size", 50))
    min_trades = int(candidate_pool_cfg.get("min_trades", 10))
    max_stale_days = int(candidate_pool_cfg.get("max_stale_days", 10))
    min_close_obs = int(candidate_pool_cfg.get("min_close_obs", 252))

    if method == "effectiveness_rank":
        w = candidate_pool_cfg.get("effectiveness_rank_weights") or {}
        return ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            strat_feats_by_rebalance=prep.strat_feats_by_decision,
            universe=prep.universe,
            topk=topk,
            min_trades=min_trades,
            w_mean=float(w.get("str_mean", 0.4)),
            w_tstat=float(w.get("str_tstat", 0.3)),
            w_win=float(w.get("str_win", 0.2)),
            w_n=float(w.get("str_n", 0.1)),
            max_stale_days=max_stale_days,
            min_close_obs=min_close_obs,
        )

    if method == "effectiveness":
        return ors.build_effectiveness_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            strat_feats_by_rebalance=prep.strat_feats_by_decision,
            universe=prep.universe,
            topk=topk,
            min_trades=min_trades,
            min_expect=float(candidate_pool_cfg.get("min_expect", 0.007)),
            min_tstat=float(candidate_pool_cfg.get("min_tstat", 2.0)),
            max_stale_days=max_stale_days,
            min_close_obs=min_close_obs,
        )

    if method == "hybrid_eff_mom":
        return ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            strat_feats_by_rebalance=prep.strat_feats_by_decision,
            ranked_by_rebalance=prep.ranked_by_decision,
            universe=prep.universe,
            topk=topk,
            w_eff=float(candidate_pool_cfg.get("w_eff", 0.65)),
            min_trades=min_trades,
            max_stale_days=max_stale_days,
            min_close_obs=min_close_obs,
        )

    raise ValueError(f"不支持的 candidate_pool.method: {method}")


def _simulate_mtm(
    *,
    prep: wf.WindowPrep,
    weights: Dict[str, float],
    rule: Rule,
    eligible_by_decision: Dict[pd.Timestamp, set[str]],
) -> Tuple[pd.Series, Dict[str, float], int, float, int]:
    eq_df, sel, met, executed, turnover, trades_by_year = ors.simulate_periodic_pool_mtm(
        trades=prep.trades_eval,
        indicators=prep.indicators,
        trading_dates=prep.calendar,
        rebalance_dates=prep.rebalance_dates,
        universe=prep.universe,
        pool_size=4,
        weights=weights,
        corr_lookback=120,
        corr_threshold=float(rule.corr_threshold),
        buffer=int(rule.buffer),
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        ranked_by_rebalance=prep.ranked_by_decision,
        corr_by_rebalance=prep.corr_by_decision,
        eligible_by_rebalance=eligible_by_decision,
        core_codes=[],
        core_slots=int(rule.core_slots),
        corr_skip_core=(not bool(rule.corr_with_core)) if int(rule.core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(rule.score_keep_delta),
        min_hold_rebalances=int(rule.min_hold_rebalances),
    )
    equity = eq_df.set_index("date")["equity"].astype(float).sort_index()
    max_trades_per_year = int(pd.to_numeric(trades_by_year, errors="coerce").max()) if trades_by_year is not None and not trades_by_year.empty else 0
    return equity, met, int(executed), float(turnover), max_trades_per_year


def _train_weights_on_train_only(
    *,
    prep_train: wf.WindowPrep,
    eligible_train: Dict[pd.Timestamp, set[str]],
    rule_for_fit: Rule,
    trials: int,
    alpha: float,
    seed: int,
    max_dd_abs: float,
    max_trades_per_year: int,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    rng = np.random.default_rng(int(seed))
    rows = []
    best_score = -1e18
    best_trades = 10**18
    best_w: Dict[str, float] = {}

    for i in range(int(trials)):
        w = ors.normalize_weights(ors.dirichlet_weights(rng, ors.FEATURES, alpha=float(alpha)))
        _, met, trades, turn, max_trades_y = _simulate_mtm(
            prep=prep_train,
            weights=w,
            rule=rule_for_fit,
            eligible_by_decision=eligible_train,
        )
        calmar = float(met.get("calmar", np.nan))
        dd = float(met.get("max_drawdown", np.nan))
        if not np.isfinite(calmar) or not np.isfinite(dd):
            continue
        if dd < -float(max_dd_abs):
            continue
        if int(max_trades_per_year) > 0 and int(max_trades_y) > int(max_trades_per_year):
            continue

        score = float(calmar)
        rows.append(
            {
                "trial": int(i),
                "score_train_calmar": float(calmar),
                "train_cagr": float(met.get("cagr", np.nan)),
                "train_max_drawdown": float(dd),
                "train_trades": int(trades),
                "train_max_trades_per_year": int(max_trades_y),
                "train_turnover_per_rebalance": float(turn),
                **{f"w_{k}": float(w.get(k, 0.0)) for k in ors.FEATURES},
            }
        )
        if score > best_score or (score == best_score and int(trades) < int(best_trades)):
            best_score = score
            best_trades = int(trades)
            best_w = dict(w)

    df = pd.DataFrame(rows).sort_values(["score_train_calmar", "train_trades"], ascending=[False, True]).reset_index(drop=True)
    if not best_w:
        raise RuntimeError("训练窗内未找到满足约束的权重（可尝试：提高trials或放宽max-dd/max-trades）")
    return best_w, df


def _weights_df(weights: Dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([{"feature": k, "weight": float(weights.get(k, 0.0))} for k in ors.FEATURES]).sort_values(
        "weight", ascending=False
    )


def _calmar(met: dict) -> float:
    return float(met.get("calmar", np.nan))


def _cagr(met: dict) -> float:
    return float(met.get("cagr", np.nan))


def _dd(met: dict) -> float:
    return float(met.get("max_drawdown", np.nan))


def main() -> int:
    p = argparse.ArgumentParser(description="严格滚动 Walk-Forward（按年滚动）评估：train=5y/val=1y/test=1y")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument(
        "--base-params",
        default="归档_20260106_稳健版/params/u192_monthly_candidate50_valSelect_train2016_2021_val2022_2023_test2024_2025_robustCalmar_trainDD007_trials600_20260108.json",
        help="读取候选池配置（candidate_pool）与策略特征参数（strategy_features），不强制使用其中 weights",
    )

    p.add_argument("--start-test-year", type=int, default=2019, help="第一个 test 年（会自动跳过数据不足的年份）")
    p.add_argument("--end-test-year", type=int, default=2026, help="最后一个 test 年（可包含当年未满）")
    p.add_argument("--train-years", type=int, default=5)
    p.add_argument("--val-years", type=int, default=1)
    p.add_argument("--frequency", default="monthly", choices=["monthly", "quarterly"])
    p.add_argument("--rebalance-timing", default="period_end", choices=["period_end", "period_start"])

    p.add_argument("--trials", type=int, default=180, help="每个 fold 训练权重随机搜索次数（仅训练窗）")
    p.add_argument("--alpha", type=float, default=1.0, help="Dirichlet 权重采样浓度")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-dd", type=float, default=0.15, help="绝对最大回撤约束（例如0.15表示 MaxDD>=-15%）")
    p.add_argument("--max-trades-per-year", type=int, default=100, help="绝对交易频率约束（按买入日计数）")

    p.add_argument("--out", default="", help="输出xlsx（默认写到归档目录）")
    args = p.parse_args()

    base_obj = json.loads(Path(str(args.base_params)).read_text(encoding="utf-8"))
    sel = base_obj.get("selection") or {}
    cand_pool_cfg = sel.get("candidate_pool") or {"enabled": True, "method": "effectiveness_rank", "pool_size": 50}
    strat_cfg = sel.get("strategy_features") or {}

    smooth_window = int(sel.get("smooth_window", 20))
    str_lookback_days = int(strat_cfg.get("str_lookback_days", 1095))
    str_shrink_k = float(strat_cfg.get("str_shrink_k", 10.0))
    str_min_trades = int(strat_cfg.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat_cfg.get("elig_min_trades", 0))

    # ruleset: defense vs attack（可扩展）
    RULES: List[Rule] = [
        Rule(name="def_core3_corr095", core_slots=3, corr_threshold=0.95, corr_with_core=True, buffer=6, score_keep_delta=0.0, min_hold_rebalances=2),
        Rule(name="att_core1_corr098", core_slots=1, corr_threshold=0.98, corr_with_core=True, buffer=6, score_keep_delta=0.0, min_hold_rebalances=2),
    ]

    data_start, data_end = _load_trades_dates(str(args.trades))
    universe = _load_universe_from_trades(str(args.trades))
    if len(universe) < 4:
        raise RuntimeError(f"universe 太小：{len(universe)}")

    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    if not trades_all_global:
        raise RuntimeError("未加载到交易记录（trades为空）")

    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source="position_opt_hold",
        position_hold_threshold=float(sel.get("position_hold_threshold", 50.0)),
    )

    fold_rows = []
    weights_by_test_year: Dict[int, Dict[str, float]] = {}
    rule_by_test_year: Dict[int, Rule] = {}
    first_train_search_df: Optional[pd.DataFrame] = None

    max_dd_abs = float(args.max_dd)
    max_trades_per_year = int(args.max_trades_per_year)

    for test_year in range(int(args.start_test_year), int(args.end_test_year) + 1):
        test_start = _year_start(test_year)
        if test_start > data_end:
            continue
        test_end = _safe_year_end(test_year, data_end)
        val_year = int(test_year) - 1
        train_end_year = int(test_year) - int(args.val_years) - 1
        train_start_year = train_end_year - int(args.train_years) + 1

        train_start = _year_start(train_start_year)
        train_end = _year_end(train_end_year)
        val_start = _year_start(val_year)
        val_end = _year_end(val_year)

        # ensure windows are within data
        if train_start < data_start or val_start < data_start:
            continue
        if val_end >= test_start:
            # ok by design; but val_end is Dec31 prev year which is < Jan1 test_year
            pass

        print(f"\n=== Fold test={test_year} | train={train_start_year}-{train_end_year} | val={val_year} ===")

        prep_train = wf.prepare_window(
            trades_all_global=trades_all_global,
            indicators=indicators,
            universe=universe,
            start_cut=pd.to_datetime(train_start),
            end_cut=pd.to_datetime(train_end),
            frequency=str(args.frequency),
            rebalance_timing=str(args.rebalance_timing),
            corr_lookback=120,
            smooth_window=int(smooth_window),
            str_lookback_days=int(str_lookback_days),
            str_shrink_k=float(str_shrink_k),
            str_min_trades=int(str_min_trades),
            elig_min_trades=int(elig_min_trades),
        )
        eligible_train = _build_candidate_pool(prep=prep_train, candidate_pool_cfg=cand_pool_cfg)

        prep_val = wf.prepare_window(
            trades_all_global=trades_all_global,
            indicators=indicators,
            universe=universe,
            start_cut=pd.to_datetime(val_start),
            end_cut=pd.to_datetime(val_end),
            frequency=str(args.frequency),
            rebalance_timing=str(args.rebalance_timing),
            corr_lookback=120,
            smooth_window=int(smooth_window),
            str_lookback_days=int(str_lookback_days),
            str_shrink_k=float(str_shrink_k),
            str_min_trades=int(str_min_trades),
            elig_min_trades=int(elig_min_trades),
        )
        eligible_val = _build_candidate_pool(prep=prep_val, candidate_pool_cfg=cand_pool_cfg)

        # Step1: train weights on train-only (fit rule uses defense as stable prior)
        fit_rule = RULES[0]
        best_w, train_search_df = _train_weights_on_train_only(
            prep_train=prep_train,
            eligible_train=eligible_train,
            rule_for_fit=fit_rule,
            trials=int(args.trials),
            alpha=float(args.alpha),
            seed=int(args.seed) + int(test_year),
            max_dd_abs=float(max_dd_abs),
            max_trades_per_year=int(max_trades_per_year),
        )
        if first_train_search_df is None:
            first_train_search_df = train_search_df.copy()

        # Step2: choose rule by robust_calmar = min(train, val) under best_w
        best_rule: Optional[Rule] = None
        best_robust = -1e18
        best_val_calmar = -1e18
        best_val_trades = 10**18
        eval_by_rule: Dict[str, dict] = {}

        for rule in RULES:
            _, met_tr, trades_tr, turn_tr, maxtr_tr = _simulate_mtm(
                prep=prep_train,
                weights=best_w,
                rule=rule,
                eligible_by_decision=eligible_train,
            )
            _, met_v, trades_v, turn_v, maxtr_v = _simulate_mtm(
                prep=prep_val,
                weights=best_w,
                rule=rule,
                eligible_by_decision=eligible_val,
            )
            eval_by_rule[str(rule.name)] = {
                "train_cagr": float(_cagr(met_tr)),
                "train_max_drawdown": float(_dd(met_tr)),
                "train_calmar": float(_calmar(met_tr)),
                "train_trades": int(trades_tr),
                "train_max_trades_per_year": int(maxtr_tr),
                "train_turnover_per_rebalance": float(turn_tr),
                "val_cagr": float(_cagr(met_v)),
                "val_max_drawdown": float(_dd(met_v)),
                "val_calmar": float(_calmar(met_v)),
                "val_trades": int(trades_v),
                "val_max_trades_per_year": int(maxtr_v),
                "val_turnover_per_rebalance": float(turn_v),
            }
            if np.isfinite(_dd(met_tr)) and _dd(met_tr) < -float(max_dd_abs):
                continue
            if np.isfinite(_dd(met_v)) and _dd(met_v) < -float(max_dd_abs):
                continue
            if int(max_trades_per_year) > 0 and (int(maxtr_tr) > int(max_trades_per_year) or int(maxtr_v) > int(max_trades_per_year)):
                continue

            robust = float(min(_calmar(met_tr), _calmar(met_v)))
            val_cal = float(_calmar(met_v))
            if (robust > best_robust) or (robust == best_robust and val_cal > best_val_calmar) or (
                robust == best_robust and val_cal == best_val_calmar and int(trades_v) < int(best_val_trades)
            ):
                best_robust = robust
                best_val_calmar = val_cal
                best_val_trades = int(trades_v)
                best_rule = rule

        if best_rule is None:
            # fallback: pick by val calmar without constraints
            best_rule = RULES[0]
            best_val_cal = -1e18
            for rule in RULES:
                row = eval_by_rule.get(str(rule.name), {})
                if float(row.get("val_calmar", -1e18)) > best_val_cal:
                    best_val_cal = float(row.get("val_calmar", -1e18))
                    best_rule = rule
            # report robust even if constraints failed
            row = eval_by_rule.get(str(best_rule.name), {})
            best_robust = float(min(row.get("train_calmar", np.nan), row.get("val_calmar", np.nan)))

        # Step3: test eval (OOS)
        prep_test = wf.prepare_window(
            trades_all_global=trades_all_global,
            indicators=indicators,
            universe=universe,
            start_cut=pd.to_datetime(test_start),
            end_cut=pd.to_datetime(test_end),
            frequency=str(args.frequency),
            rebalance_timing=str(args.rebalance_timing),
            corr_lookback=120,
            smooth_window=int(smooth_window),
            str_lookback_days=int(str_lookback_days),
            str_shrink_k=float(str_shrink_k),
            str_min_trades=int(str_min_trades),
            elig_min_trades=int(elig_min_trades),
        )
        eligible_test = _build_candidate_pool(prep=prep_test, candidate_pool_cfg=cand_pool_cfg)

        eq_t, met_t, trades_t, turn_t, maxtr_t = _simulate_mtm(
            prep=prep_test,
            weights=best_w,
            rule=best_rule,
            eligible_by_decision=eligible_test,
        )
        sel_row = eval_by_rule.get(str(best_rule.name), {})

        fold_rows.append(
            {
                "test_year": int(test_year),
                "train_years": f"{train_start_year}-{train_end_year}",
                "val_year": int(val_year),
                "test_start": pd.to_datetime(test_start),
                "test_end": pd.to_datetime(test_end),
                "weights_fit_rule": str(fit_rule.name),
                "selected_rule": str(best_rule.name),
                "selected_core_slots": int(best_rule.core_slots),
                "selected_corr_threshold": float(best_rule.corr_threshold),
                "robust_calmar_train_val": float(best_robust) if np.isfinite(best_robust) else np.nan,
                "train_cagr": float(sel_row.get("train_cagr", np.nan)),
                "train_max_drawdown": float(sel_row.get("train_max_drawdown", np.nan)),
                "train_calmar": float(sel_row.get("train_calmar", np.nan)),
                "train_trades": int(sel_row.get("train_trades", 0)),
                "train_max_trades_per_year": int(sel_row.get("train_max_trades_per_year", 0)),
                "val_cagr": float(sel_row.get("val_cagr", np.nan)),
                "val_max_drawdown": float(sel_row.get("val_max_drawdown", np.nan)),
                "val_calmar": float(sel_row.get("val_calmar", np.nan)),
                "val_trades": int(sel_row.get("val_trades", 0)),
                "val_max_trades_per_year": int(sel_row.get("val_max_trades_per_year", 0)),
                "test_cagr": float(_cagr(met_t)),
                "test_max_drawdown": float(_dd(met_t)),
                "test_calmar": float(_calmar(met_t)),
                "test_trades": int(trades_t),
                "test_max_trades_per_year": int(maxtr_t),
                "test_turnover_per_rebalance": float(turn_t),
            }
        )
        weights_by_test_year[int(test_year)] = dict(best_w)
        rule_by_test_year[int(test_year)] = best_rule

    folds_df = pd.DataFrame(fold_rows)
    if folds_df.empty:
        raise RuntimeError("没有生成任何fold结果（检查 start/end year 与数据覆盖）")

    # Build stitched OOS curve with dynamic weights + dynamic rule-by-year (by rebalance_date year)
    oos_start = pd.to_datetime(folds_df["test_start"].min())
    oos_end = pd.to_datetime(folds_df["test_end"].max())
    prep_oos = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=pd.to_datetime(oos_start),
        end_cut=pd.to_datetime(oos_end),
        frequency=str(args.frequency),
        rebalance_timing=str(args.rebalance_timing),
        corr_lookback=120,
        smooth_window=int(smooth_window),
        str_lookback_days=int(str_lookback_days),
        str_shrink_k=float(str_shrink_k),
        str_min_trades=int(str_min_trades),
        elig_min_trades=int(elig_min_trades),
    )
    eligible_oos = _build_candidate_pool(prep=prep_oos, candidate_pool_cfg=cand_pool_cfg)

    def _year_rule(y: int, default_rule: Rule) -> Rule:
        r = rule_by_test_year.get(int(y))
        return r if r is not None else default_rule

    def _year_weights(y: int, default_w: Dict[str, float]) -> Dict[str, float]:
        w = weights_by_test_year.get(int(y))
        return w if w is not None else default_w

    # maps keyed by decision_date(asof); year determined by rebalance_date
    weights_by_decision: Dict[pd.Timestamp, Dict[str, float]] = {}
    core_slots_by_decision: Dict[pd.Timestamp, int] = {}
    corr_thr_by_decision: Dict[pd.Timestamp, float] = {}
    buffer_by_decision: Dict[pd.Timestamp, int] = {}
    delta_by_decision: Dict[pd.Timestamp, float] = {}
    minhold_by_decision: Dict[pd.Timestamp, int] = {}

    default_w_any = next(iter(weights_by_test_year.values()))
    default_rule_any = next(iter(rule_by_test_year.values()))

    for rb_date in prep_oos.rebalance_dates:
        rb_date = pd.to_datetime(rb_date)
        asof = pd.to_datetime(prep_oos.rebalance_map.get(rb_date, rb_date))
        y = int(rb_date.year)
        w = _year_weights(y, default_w_any)
        rule = _year_rule(y, default_rule_any)

        weights_by_decision[asof] = dict(w)
        core_slots_by_decision[asof] = int(rule.core_slots)
        corr_thr_by_decision[asof] = float(rule.corr_threshold)
        buffer_by_decision[asof] = int(rule.buffer)
        delta_by_decision[asof] = float(rule.score_keep_delta)
        minhold_by_decision[asof] = int(rule.min_hold_rebalances)

    # helper: run a stitched sim with constant corr_with_core (True) but dynamic core_slots/corr_threshold
    def _run_stitched(name: str, forced_rule: Optional[Rule]) -> Tuple[pd.Series, Dict[str, float], int, float, int, pd.DataFrame]:
        if forced_rule is None:
            core_slots_map = dict(core_slots_by_decision)
            corr_thr_map = dict(corr_thr_by_decision)
            buffer_map = dict(buffer_by_decision)
            delta_map = dict(delta_by_decision)
            minhold_map = dict(minhold_by_decision)
        else:
            core_slots_map = {asof: int(forced_rule.core_slots) for asof in weights_by_decision.keys()}
            corr_thr_map = {asof: float(forced_rule.corr_threshold) for asof in weights_by_decision.keys()}
            buffer_map = {asof: int(forced_rule.buffer) for asof in weights_by_decision.keys()}
            delta_map = {asof: float(forced_rule.score_keep_delta) for asof in weights_by_decision.keys()}
            minhold_map = {asof: int(forced_rule.min_hold_rebalances) for asof in weights_by_decision.keys()}

        eq_df, sel_df, met, executed, turnover, by_year = ors.simulate_periodic_pool_mtm(
            trades=prep_oos.trades_eval,
            indicators=prep_oos.indicators,
            trading_dates=prep_oos.calendar,
            rebalance_dates=prep_oos.rebalance_dates,
            universe=prep_oos.universe,
            pool_size=4,
            weights=default_w_any,
            corr_lookback=120,
            corr_threshold=float(default_rule_any.corr_threshold),
            buffer=int(default_rule_any.buffer),
            close_matrix=prep_oos.close_matrix,
            trade_lookup_idx=prep_oos.trade_lookup_idx,
            date_to_idx=prep_oos.date_to_idx,
            ranked_by_rebalance=prep_oos.ranked_by_decision,
            corr_by_rebalance=prep_oos.corr_by_decision,
            eligible_by_rebalance=eligible_oos,
            core_codes=[],
            core_slots=int(default_rule_any.core_slots),
            corr_skip_core=False,
            rebalance_map=prep_oos.rebalance_map,
            score_keep_delta=float(default_rule_any.score_keep_delta),
            min_hold_rebalances=int(default_rule_any.min_hold_rebalances),
            weights_by_rebalance=weights_by_decision,
            buffer_by_rebalance=buffer_map,
            score_keep_delta_by_rebalance=delta_map,
            min_hold_rebalances_by_rebalance=minhold_map,
            core_slots_by_rebalance=core_slots_map,
            corr_threshold_by_rebalance=corr_thr_map,
        )
        equity = eq_df.set_index("date")["equity"].astype(float).sort_index()
        max_trades_y = int(pd.to_numeric(by_year, errors="coerce").max()) if by_year is not None and not by_year.empty else 0
        return equity, met, int(executed), float(turnover), int(max_trades_y), sel_df

    # stitched strategies
    wfo_eq, wfo_met, wfo_trades, wfo_turn, wfo_maxtr, wfo_sel = _run_stitched("wfo", forced_rule=None)
    def_eq, def_met, def_trades, def_turn, def_maxtr, def_sel = _run_stitched("def", forced_rule=RULES[0])
    att_eq, att_met, att_trades, att_turn, att_maxtr, att_sel = _run_stitched("att", forced_rule=RULES[1])

    summary_df = pd.DataFrame(
        [
            {
                "strategy": "WFO_selected_rule_by_year",
                "oos_start": oos_start,
                "oos_end": oos_end,
                "cagr": float(wfo_met.get("cagr", np.nan)),
                "max_drawdown": float(wfo_met.get("max_drawdown", np.nan)),
                "calmar": float(wfo_met.get("calmar", np.nan)),
                "trades": int(wfo_trades),
                "max_trades_per_year": int(wfo_maxtr),
                "turnover_per_rebalance": float(wfo_turn),
            },
            {
                "strategy": "Always_defense_core3_corr0.95",
                "oos_start": oos_start,
                "oos_end": oos_end,
                "cagr": float(def_met.get("cagr", np.nan)),
                "max_drawdown": float(def_met.get("max_drawdown", np.nan)),
                "calmar": float(def_met.get("calmar", np.nan)),
                "trades": int(def_trades),
                "max_trades_per_year": int(def_maxtr),
                "turnover_per_rebalance": float(def_turn),
            },
            {
                "strategy": "Always_attack_core1_corr0.98",
                "oos_start": oos_start,
                "oos_end": oos_end,
                "cagr": float(att_met.get("cagr", np.nan)),
                "max_drawdown": float(att_met.get("max_drawdown", np.nan)),
                "calmar": float(att_met.get("calmar", np.nan)),
                "trades": int(att_trades),
                "max_trades_per_year": int(att_maxtr),
                "turnover_per_rebalance": float(att_turn),
            },
        ]
    )

    # output
    out_path = str(args.out).strip()
    if not out_path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"归档_20260106_稳健版/xlsx/wfo_rolling_yearly_train{int(args.train_years)}_val{int(args.val_years)}_test1_{stamp}.xlsx"
    out_path = str(Path(out_path))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    cfg_rows = [
        ("trades", str(args.trades)),
        ("processed_dir", str(args.processed_dir)),
        ("base_params", str(args.base_params)),
        ("frequency", str(args.frequency)),
        ("rebalance_timing", str(args.rebalance_timing)),
        ("train_years", int(args.train_years)),
        ("val_years", int(args.val_years)),
        ("objective_rule_select", "robust_calmar=min(train_calmar,val_calmar)"),
        ("weights_fit", "train_only (dirichlet random search)"),
        ("trials", int(args.trials)),
        ("alpha", float(args.alpha)),
        ("seed", int(args.seed)),
        ("max_dd_abs", float(args.max_dd)),
        ("max_trades_per_year", int(args.max_trades_per_year)),
        ("candidate_pool", json.dumps(cand_pool_cfg, ensure_ascii=False)),
        ("strategy_features", json.dumps(strat_cfg, ensure_ascii=False)),
        ("rules", json.dumps([r.__dict__ for r in RULES], ensure_ascii=False)),
    ]
    config_df = pd.DataFrame(cfg_rows, columns=["key", "value"])

    weights_year_rows = []
    for y in sorted(weights_by_test_year.keys()):
        w = weights_by_test_year[y]
        for f in ors.FEATURES:
            weights_year_rows.append({"test_year": int(y), "feature": str(f), "weight": float(w.get(f, 0.0))})
    weights_year_df = pd.DataFrame(weights_year_rows).sort_values(["test_year", "weight"], ascending=[True, False])

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        config_df.to_excel(writer, sheet_name="config", index=False)
        folds_df.to_excel(writer, sheet_name="folds", index=False)
        weights_year_df.to_excel(writer, sheet_name="weights_by_year", index=False)

        pd.DataFrame({"date": wfo_eq.index, "equity": wfo_eq.values}).to_excel(writer, sheet_name="equity_wfo", index=False)
        pd.DataFrame({"date": def_eq.index, "equity": def_eq.values}).to_excel(writer, sheet_name="equity_def", index=False)
        pd.DataFrame({"date": att_eq.index, "equity": att_eq.values}).to_excel(writer, sheet_name="equity_att", index=False)

        wfo_sel.to_excel(writer, sheet_name="sel_wfo", index=False)
        def_sel.to_excel(writer, sheet_name="sel_def", index=False)
        att_sel.to_excel(writer, sheet_name="sel_att", index=False)

        # store only the first fold weight search table for quick inspection
        if first_train_search_df is not None:
            first_year = int(sorted(weights_by_test_year.keys())[0])
            first_train_search_df.to_excel(writer, sheet_name=f"train_weight_search_{first_year}", index=False)

    print(f"\nDone. WFO rolling report saved to: {out_path}")
    print(summary_df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
