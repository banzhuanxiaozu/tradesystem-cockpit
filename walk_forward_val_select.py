"""
Walk-forward：用训练窗搜索权重，用验证窗选权重（避免“只对训练窗最优”）

设计目的
- 训练窗：只负责“生成候选权重”（随机搜索）
- 验证窗：用于“模型选择”（按验证窗指标挑最优权重）
- 测试窗：完全冻结权重，仅做最终 OOS 评估

说明
- 只做“选池叠加层”：不改原策略信号；交易进出由交易明细 buy/sell 决定
- MTM盯市：用于最大回撤/修复等风控口径
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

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


def _parse_codes(s: str) -> List[str]:
    if not str(s).strip():
        return []
    out: List[str] = []
    for part in str(s).split(","):
        c = ors.normalize_index_code(part)
        if c:
            out.append(c)
    return list(dict.fromkeys(out))


def _load_universe_from_trades(trades_xlsx: str) -> List[str]:
    df = pd.read_excel(trades_xlsx, usecols=["指数代码"])
    codes = df["指数代码"].dropna().map(ors.normalize_index_code)
    codes = [c for c in codes.astype(str).tolist() if str(c).strip()]
    return sorted(dict.fromkeys(codes))


def _eligibility_to_df(eligible: Dict[pd.Timestamp, set[str]]) -> pd.DataFrame:
    rows = []
    for d in sorted(eligible.keys()):
        codes = sorted([str(c) for c in eligible.get(d, set()) if str(c).strip()])
        rows.append({"decision_date": pd.to_datetime(d), "n": int(len(codes)), "candidate_pool": ",".join(codes)})
    return pd.DataFrame(rows)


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


def _score_row(row: dict, mode: str) -> float:
    if str(mode) == "val_cagr":
        return float(row.get("val_cagr", -1e18))
    if str(mode) == "val_calmar":
        return float(row.get("val_calmar", -1e18))
    if str(mode) == "robust_calmar":
        return float(min(row.get("train_calmar", -1e18), row.get("val_calmar", -1e18)))
    if str(mode) == "min_trades":
        # 越小越好：后面会用升序选，所以这里返回 trades
        return float(row.get("val_trades", 1e18))
    raise ValueError(f"不支持的 pick_mode: {mode}")


def _pick_best(df: pd.DataFrame, scenario: Scenario) -> pd.Series:
    if df.empty:
        raise ValueError("无可用结果（df为空）")

    mode = str(scenario.pick_mode)
    scored = df.copy()
    scored["pick_score"] = scored.apply(lambda r: _score_row(r.to_dict(), mode), axis=1)

    if mode == "min_trades":
        scored = scored.sort_values(["pick_score", "val_cagr"], ascending=[True, False])
    else:
        scored = scored.sort_values(["pick_score", "val_trades"], ascending=[False, True])
    return scored.iloc[0]


def _row_to_weights(row: pd.Series) -> Dict[str, float]:
    w = {f: float(row.get(f"w_{f}", 0.0)) for f in ors.FEATURES}
    return ors.normalize_weights(w)


def _weights_df(weights: Dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([{"feature": k, "weight": float(weights.get(k, 0.0))} for k in ors.FEATURES])


def main() -> int:
    parser = argparse.ArgumentParser(description="Walk-forward：train搜权重，val选权重，test仅评估")
    parser.add_argument("--trades", default="交易明细_20260103_211114.xlsx")
    parser.add_argument("--processed-dir", default="指数策略/processed_data")

    parser.add_argument(
        "--portfolio-mode",
        default="slot_mtm",
        choices=["slot_mtm", "eqw_rebalance"],
        help="组合口径：slot_mtm=原slot漂移口径；eqw_rebalance=月度等权再平衡（更贴近实盘）",
    )
    parser.add_argument("--cash-annual-rate", type=float, default=0.0, help="组合层现金年化（eqw_rebalance口径生效）")
    parser.add_argument("--single-side-fee", type=float, default=0.0001, help="组合层手续费：单边费率（eqw_rebalance口径生效）")
    parser.add_argument(
        "--catchup-entry",
        action="store_true",
        help="允许换池后‘补仓’：当指数入选但信号已在持仓区间时，当日收盘入场（eqw_rebalance口径生效）",
    )

    parser.add_argument("--universe-trades-all", action="store_true")
    parser.add_argument("--universe", default="", help="直接指定候选池（逗号分隔），优先级高于 --universe-xlsx")
    parser.add_argument("--universe-xlsx", default="", help="从“指数有效性分类”Excel加载候选池")
    parser.add_argument("--universe-sheet", default=ors.DEFAULT_CLASSIFICATION_SHEET)
    parser.add_argument("--universe-expect-min", type=float, default=0.7)
    parser.add_argument("--universe-sig", default="有效")
    parser.add_argument("--exclude", default="", help="从候选池排除（逗号分隔）")

    parser.add_argument("--train-start", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-start", default="2022-01-01")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--test-start", default="2024-01-01")
    parser.add_argument("--test-end", default="2025-12-31")

    parser.add_argument("--frequency", default="monthly", choices=["quarterly", "monthly"])
    parser.add_argument("--rebalance-timing", default="period_end", choices=["period_start", "period_end"])
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--core", default="", help="固定核心指数代码（逗号分隔）；为空=核心也动态选择")
    parser.add_argument("--core-slots", type=int, default=3)
    parser.add_argument("--corr-with-core", action="store_true")

    parser.add_argument("--smooth", type=int, default=20)
    parser.add_argument("--corr-lookback", type=int, default=120)
    parser.add_argument("--corr-threshold", type=float, default=0.95)
    parser.add_argument("--buffer", type=int, default=6)
    parser.add_argument("--score-keep-delta", type=float, default=0.0)
    parser.add_argument("--min-hold-rebalances", type=int, default=2)

    parser.add_argument("--str-lookback-days", type=int, default=1095)
    parser.add_argument("--str-shrink-k", type=float, default=10.0)
    parser.add_argument("--str-min-trades", type=int, default=5)
    parser.add_argument("--elig-min-trades", type=int, default=0)

    parser.add_argument("--trials", type=int, default=1200)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)

    parser.add_argument("--candidate-pool-size", type=int, default=50)
    parser.add_argument(
        "--candidate-method",
        default="effectiveness_rank",
        choices=["effectiveness_rank", "hybrid_eff_mom", "effectiveness"],
    )
    parser.add_argument("--candidate-max-stale-days", type=int, default=10)
    parser.add_argument("--candidate-min-close-obs", type=int, default=252)
    parser.add_argument("--candidate-min-trades", type=int, default=10)
    parser.add_argument("--candidate-min-expect", type=float, default=0.007)
    parser.add_argument("--candidate-min-tstat", type=float, default=2.0)
    parser.add_argument("--candidate-w-eff", type=float, default=0.65)
    parser.add_argument("--candidate-eff-w-mean", type=float, default=0.4)
    parser.add_argument("--candidate-eff-w-tstat", type=float, default=0.3)
    parser.add_argument("--candidate-eff-w-win", type=float, default=0.2)
    parser.add_argument("--candidate-eff-w-n", type=float, default=0.1)

    parser.add_argument("--scenario", default="robust_calmar", choices=["robust_calmar", "val_calmar", "val_cagr", "min_trades"])
    parser.add_argument("--train-cagr-tol", type=float, default=0.0)
    parser.add_argument("--train-dd-worse", type=float, default=0.03)
    parser.add_argument("--val-cagr-tol", type=float, default=0.0)
    parser.add_argument("--val-dd-worse", type=float, default=0.03)
    parser.add_argument("--output-xlsx", default="", help="输出Excel（默认写到归档目录）")
    parser.add_argument("--output-params", default="", help="输出params JSON（默认写到归档目录）")
    args = parser.parse_args()

    # universe
    if bool(args.universe_trades_all):
        universe = _load_universe_from_trades(str(args.trades))
    elif str(args.universe).strip():
        universe = _parse_codes(str(args.universe))
    elif str(args.universe_xlsx).strip():
        universe = ors.load_universe_from_effectiveness_xlsx(
            str(args.universe_xlsx),
            sheet=str(args.universe_sheet),
            expect_min=float(args.universe_expect_min),
            sig_label=str(args.universe_sig),
        )
    else:
        raise ValueError("请提供 --universe-trades-all 或 --universe 或 --universe-xlsx")
    universe = [c for c in universe if c and c not in set(_parse_codes(str(args.exclude)))]
    if len(universe) < 4:
        raise ValueError(f"universe({len(universe)}) 太小")

    # load data
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    if not trades_all_global:
        raise RuntimeError("未加载到交易记录")
    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(args.smooth),
        poshold_source="position_opt_hold",
        position_hold_threshold=50.0,
    )

    core_codes = _parse_codes(str(args.core))
    if core_codes:
        missing = [c for c in core_codes if c not in set(universe)]
        if missing:
            raise ValueError(f"core codes 不在 universe 中: {missing}")
        if int(args.core_slots) <= 0:
            args.core_slots = min(len(core_codes), int(args.pool_size))
        if int(args.core_slots) > len(core_codes):
            raise ValueError("core-slots 不能大于 core 代码数量")
        if int(args.core_slots) > int(args.pool_size):
            raise ValueError("core-slots 不能大于 pool-size")

    train_start = pd.to_datetime(args.train_start)
    train_end = pd.to_datetime(args.train_end)
    val_start = pd.to_datetime(args.val_start)
    val_end = pd.to_datetime(args.val_end)
    test_start = pd.to_datetime(args.test_start)
    test_end = pd.to_datetime(args.test_end)

    prep_train = wf.prepare_window(
        trades_all_global=trades_all_global,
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
    prep_val = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=val_start,
        end_cut=val_end,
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
        trades_all_global=trades_all_global,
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

    # candidate pool overrides
    eligible_train: Optional[Dict[pd.Timestamp, set[str]]] = None
    eligible_val: Optional[Dict[pd.Timestamp, set[str]]] = None
    eligible_test: Optional[Dict[pd.Timestamp, set[str]]] = None
    if int(args.candidate_pool_size) > 0:
        method = str(args.candidate_method)
        if method == "hybrid_eff_mom":
            eligible_train = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
                indicators=prep_train.indicators,
                ranked_by_rebalance=prep_train.ranked_by_decision,
                universe=prep_train.universe,
                topk=int(args.candidate_pool_size),
                w_eff=float(args.candidate_w_eff),
                min_trades=int(args.candidate_min_trades),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
            eligible_val = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
                indicators=prep_val.indicators,
                ranked_by_rebalance=prep_val.ranked_by_decision,
                universe=prep_val.universe,
                topk=int(args.candidate_pool_size),
                w_eff=float(args.candidate_w_eff),
                min_trades=int(args.candidate_min_trades),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
            eligible_test = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
                indicators=prep_test.indicators,
                ranked_by_rebalance=prep_test.ranked_by_decision,
                universe=prep_test.universe,
                topk=int(args.candidate_pool_size),
                w_eff=float(args.candidate_w_eff),
                min_trades=int(args.candidate_min_trades),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
        elif method == "effectiveness_rank":
            eligible_train = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
                indicators=prep_train.indicators,
                strat_feats_by_rebalance=prep_train.strat_feats_by_decision,
                universe=prep_train.universe,
                topk=int(args.candidate_pool_size),
                min_trades=int(args.candidate_min_trades),
                w_mean=float(args.candidate_eff_w_mean),
                w_tstat=float(args.candidate_eff_w_tstat),
                w_win=float(args.candidate_eff_w_win),
                w_n=float(args.candidate_eff_w_n),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
            eligible_val = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
                indicators=prep_val.indicators,
                strat_feats_by_rebalance=prep_val.strat_feats_by_decision,
                universe=prep_val.universe,
                topk=int(args.candidate_pool_size),
                min_trades=int(args.candidate_min_trades),
                w_mean=float(args.candidate_eff_w_mean),
                w_tstat=float(args.candidate_eff_w_tstat),
                w_win=float(args.candidate_eff_w_win),
                w_n=float(args.candidate_eff_w_n),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
            eligible_test = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
                indicators=prep_test.indicators,
                strat_feats_by_rebalance=prep_test.strat_feats_by_decision,
                universe=prep_test.universe,
                topk=int(args.candidate_pool_size),
                min_trades=int(args.candidate_min_trades),
                w_mean=float(args.candidate_eff_w_mean),
                w_tstat=float(args.candidate_eff_w_tstat),
                w_win=float(args.candidate_eff_w_win),
                w_n=float(args.candidate_eff_w_n),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
        elif method == "effectiveness":
            eligible_train = ors.build_effectiveness_topk_eligibility_by_rebalance(
                indicators=prep_train.indicators,
                strat_feats_by_rebalance=prep_train.strat_feats_by_decision,
                universe=prep_train.universe,
                topk=int(args.candidate_pool_size),
                min_trades=int(args.candidate_min_trades),
                min_expect=float(args.candidate_min_expect),
                min_tstat=float(args.candidate_min_tstat),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
            eligible_val = ors.build_effectiveness_topk_eligibility_by_rebalance(
                indicators=prep_val.indicators,
                strat_feats_by_rebalance=prep_val.strat_feats_by_decision,
                universe=prep_val.universe,
                topk=int(args.candidate_pool_size),
                min_trades=int(args.candidate_min_trades),
                min_expect=float(args.candidate_min_expect),
                min_tstat=float(args.candidate_min_tstat),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
            eligible_test = ors.build_effectiveness_topk_eligibility_by_rebalance(
                indicators=prep_test.indicators,
                strat_feats_by_rebalance=prep_test.strat_feats_by_decision,
                universe=prep_test.universe,
                topk=int(args.candidate_pool_size),
                min_trades=int(args.candidate_min_trades),
                min_expect=float(args.candidate_min_expect),
                min_tstat=float(args.candidate_min_tstat),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
        else:
            raise ValueError("不支持的 candidate-method")

    scenario = Scenario(
        name=str(args.scenario),
        description="train搜权重，val选权重",
        train_cagr_tol=float(args.train_cagr_tol),
        train_dd_worse=float(args.train_dd_worse),
        val_cagr_tol=float(args.val_cagr_tol),
        val_dd_worse=float(args.val_dd_worse),
        pick_mode=str(args.scenario),
    )

    rng = np.random.default_rng(int(args.seed))
    rows = []
    for i in range(int(args.trials)):
        w = ors.normalize_weights(ors.dirichlet_weights(rng, ors.FEATURES, alpha=float(args.alpha)))

        _, _, train_met, train_trades, train_turn = wf.simulate_with_weights(
            prep=prep_train,
            weights=w,
            pool_size=int(args.pool_size),
            core_codes=core_codes,
            core_slots=int(args.core_slots),
            corr_with_core=bool(args.corr_with_core),
            corr_lookback=int(args.corr_lookback),
            corr_threshold=float(args.corr_threshold),
            buffer=int(args.buffer),
            score_keep_delta=float(args.score_keep_delta),
            min_hold_rebalances=int(args.min_hold_rebalances),
            eligible_by_rebalance_override=eligible_train,
            portfolio_mode=str(args.portfolio_mode),
            cash_annual_rate=float(args.cash_annual_rate),
            single_side_fee=float(args.single_side_fee),
            catchup_entry=bool(args.catchup_entry),
        )

        if not _feasible(met=train_met, base=prep_train.base_metrics, cagr_tol=scenario.train_cagr_tol, dd_worse=scenario.train_dd_worse):
            continue

        _, _, val_met, val_trades, val_turn = wf.simulate_with_weights(
            prep=prep_val,
            weights=w,
            pool_size=int(args.pool_size),
            core_codes=core_codes,
            core_slots=int(args.core_slots),
            corr_with_core=bool(args.corr_with_core),
            corr_lookback=int(args.corr_lookback),
            corr_threshold=float(args.corr_threshold),
            buffer=int(args.buffer),
            score_keep_delta=float(args.score_keep_delta),
            min_hold_rebalances=int(args.min_hold_rebalances),
            eligible_by_rebalance_override=eligible_val,
            portfolio_mode=str(args.portfolio_mode),
            cash_annual_rate=float(args.cash_annual_rate),
            single_side_fee=float(args.single_side_fee),
            catchup_entry=bool(args.catchup_entry),
        )

        if not _feasible(met=val_met, base=prep_val.base_metrics, cagr_tol=scenario.val_cagr_tol, dd_worse=scenario.val_dd_worse):
            continue

        rows.append(
            {
                "trial": int(i),
                "train_trades": int(train_trades),
                "train_turnover_per_rebalance": float(train_turn),
                "train_cagr": float(train_met.get("cagr", np.nan)),
                "train_max_drawdown": float(train_met.get("max_drawdown", np.nan)),
                "train_calmar": float(train_met.get("calmar", np.nan)),
                "val_trades": int(val_trades),
                "val_turnover_per_rebalance": float(val_turn),
                "val_cagr": float(val_met.get("cagr", np.nan)),
                "val_max_drawdown": float(val_met.get("max_drawdown", np.nan)),
                "val_calmar": float(val_met.get("calmar", np.nan)),
                **{f"w_{k}": float(w.get(k, 0.0)) for k in ors.FEATURES},
            }
        )

    results = pd.DataFrame(rows)
    if results.empty:
        raise RuntimeError("没有任何权重同时通过 train/val 约束（可尝试：提高trials或放宽dd_worse）")

    best = _pick_best(results, scenario=scenario)
    best_weights = _row_to_weights(best)

    # final eval (train/val/test)
    train_eq, train_sel, train_met, train_trades, train_turn = wf.simulate_with_weights(
        prep=prep_train,
        weights=best_weights,
        pool_size=int(args.pool_size),
        core_codes=core_codes,
        core_slots=int(args.core_slots),
        corr_with_core=bool(args.corr_with_core),
        corr_lookback=int(args.corr_lookback),
        corr_threshold=float(args.corr_threshold),
        buffer=int(args.buffer),
        score_keep_delta=float(args.score_keep_delta),
        min_hold_rebalances=int(args.min_hold_rebalances),
        eligible_by_rebalance_override=eligible_train,
        portfolio_mode=str(args.portfolio_mode),
        cash_annual_rate=float(args.cash_annual_rate),
        single_side_fee=float(args.single_side_fee),
        catchup_entry=bool(args.catchup_entry),
    )
    val_eq, val_sel, val_met, val_trades, val_turn = wf.simulate_with_weights(
        prep=prep_val,
        weights=best_weights,
        pool_size=int(args.pool_size),
        core_codes=core_codes,
        core_slots=int(args.core_slots),
        corr_with_core=bool(args.corr_with_core),
        corr_lookback=int(args.corr_lookback),
        corr_threshold=float(args.corr_threshold),
        buffer=int(args.buffer),
        score_keep_delta=float(args.score_keep_delta),
        min_hold_rebalances=int(args.min_hold_rebalances),
        eligible_by_rebalance_override=eligible_val,
        portfolio_mode=str(args.portfolio_mode),
        cash_annual_rate=float(args.cash_annual_rate),
        single_side_fee=float(args.single_side_fee),
        catchup_entry=bool(args.catchup_entry),
    )
    test_eq, test_sel, test_met, test_trades, test_turn = wf.simulate_with_weights(
        prep=prep_test,
        weights=best_weights,
        pool_size=int(args.pool_size),
        core_codes=core_codes,
        core_slots=int(args.core_slots),
        corr_with_core=bool(args.corr_with_core),
        corr_lookback=int(args.corr_lookback),
        corr_threshold=float(args.corr_threshold),
        buffer=int(args.buffer),
        score_keep_delta=float(args.score_keep_delta),
        min_hold_rebalances=int(args.min_hold_rebalances),
        eligible_by_rebalance_override=eligible_test,
        portfolio_mode=str(args.portfolio_mode),
        cash_annual_rate=float(args.cash_annual_rate),
        single_side_fee=float(args.single_side_fee),
        catchup_entry=bool(args.catchup_entry),
    )

    summary = pd.DataFrame(
        [
            {
                "scenario": "baseline",
                "window": "train",
                "cagr": float(prep_train.base_metrics.get("cagr", np.nan)),
                "max_drawdown": float(prep_train.base_metrics.get("max_drawdown", np.nan)),
                "calmar": float(prep_train.base_metrics.get("calmar", np.nan)),
                "trades": int(prep_train.base_trades),
            },
            {
                "scenario": "baseline",
                "window": "val",
                "cagr": float(prep_val.base_metrics.get("cagr", np.nan)),
                "max_drawdown": float(prep_val.base_metrics.get("max_drawdown", np.nan)),
                "calmar": float(prep_val.base_metrics.get("calmar", np.nan)),
                "trades": int(prep_val.base_trades),
            },
            {
                "scenario": "baseline",
                "window": "test",
                "cagr": float(prep_test.base_metrics.get("cagr", np.nan)),
                "max_drawdown": float(prep_test.base_metrics.get("max_drawdown", np.nan)),
                "calmar": float(prep_test.base_metrics.get("calmar", np.nan)),
                "trades": int(prep_test.base_trades),
            },
            {
                "scenario": str(args.scenario),
                "window": "train",
                "cagr": float(train_met.get("cagr", np.nan)),
                "max_drawdown": float(train_met.get("max_drawdown", np.nan)),
                "calmar": float(train_met.get("calmar", np.nan)),
                "trades": int(train_trades),
            },
            {
                "scenario": str(args.scenario),
                "window": "val",
                "cagr": float(val_met.get("cagr", np.nan)),
                "max_drawdown": float(val_met.get("max_drawdown", np.nan)),
                "calmar": float(val_met.get("calmar", np.nan)),
                "trades": int(val_trades),
            },
            {
                "scenario": str(args.scenario),
                "window": "test",
                "cagr": float(test_met.get("cagr", np.nan)),
                "max_drawdown": float(test_met.get("max_drawdown", np.nan)),
                "calmar": float(test_met.get("calmar", np.nan)),
                "trades": int(test_trades),
            },
        ]
    )

    out_xlsx = str(args.output_xlsx).strip()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not out_xlsx:
        out_xlsx = f"归档_20260106_稳健版/xlsx/wf_valSelect_{len(universe)}_{args.frequency}_{args.rebalance_timing}_{ts}.xlsx"

    config = pd.DataFrame(
        [
            {"trades": str(args.trades), "processed_dir": str(args.processed_dir)},
            {"universe_n": int(len(universe)), "frequency": str(args.frequency), "rebalance_timing": str(args.rebalance_timing)},
            {
                "portfolio_mode": str(args.portfolio_mode),
                "cash_annual_rate": float(args.cash_annual_rate),
                "single_side_fee": float(args.single_side_fee),
                "catchup_entry": bool(args.catchup_entry),
            },
            {
                "pool_size": int(args.pool_size),
                "core_slots": int(args.core_slots),
                "corr_with_core": bool(args.corr_with_core),
                "corr_lookback": int(args.corr_lookback),
                "corr_threshold": float(args.corr_threshold),
                "buffer": int(args.buffer),
                "score_keep_delta": float(args.score_keep_delta),
                "min_hold_rebalances": int(args.min_hold_rebalances),
            },
            {
                "smooth": int(args.smooth),
                "str_lookback_days": int(args.str_lookback_days),
                "str_shrink_k": float(args.str_shrink_k),
                "str_min_trades": int(args.str_min_trades),
                "elig_min_trades": int(args.elig_min_trades),
            },
            {
                "candidate_pool_size": int(args.candidate_pool_size),
                "candidate_method": str(args.candidate_method),
                "candidate_min_trades": int(args.candidate_min_trades),
                "candidate_max_stale_days": int(args.candidate_max_stale_days),
                "candidate_min_close_obs": int(args.candidate_min_close_obs),
                "candidate_w_eff": float(args.candidate_w_eff),
                "candidate_eff_w_mean": float(args.candidate_eff_w_mean),
                "candidate_eff_w_tstat": float(args.candidate_eff_w_tstat),
                "candidate_eff_w_win": float(args.candidate_eff_w_win),
                "candidate_eff_w_n": float(args.candidate_eff_w_n),
            },
            {"train": f"{train_start.date()}..{train_end.date()}"},
            {"val": f"{val_start.date()}..{val_end.date()}"},
            {"test": f"{test_start.date()}..{test_end.date()}"},
            {"trials": int(args.trials), "alpha": float(args.alpha), "seed": int(args.seed), "scenario": str(args.scenario)},
        ]
    )

    top = results.copy()
    top["pick_score"] = top.apply(lambda r: _score_row(r.to_dict(), str(args.scenario)), axis=1)
    top = top.sort_values("pick_score", ascending=(str(args.scenario) == "min_trades")).head(200).reset_index(drop=True)

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        config.to_excel(writer, sheet_name="config", index=False)
        pd.DataFrame({"code": universe}).to_excel(writer, sheet_name="universe", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        _weights_df(best_weights).to_excel(writer, sheet_name="weights", index=False)
        top.to_excel(writer, sheet_name="search_top200", index=False)
        prep_train.base_equity.to_excel(writer, sheet_name="baseline_train", index=False)
        prep_val.base_equity.to_excel(writer, sheet_name="baseline_val", index=False)
        prep_test.base_equity.to_excel(writer, sheet_name="baseline_test", index=False)
        train_eq.to_excel(writer, sheet_name="best_train", index=False)
        val_eq.to_excel(writer, sheet_name="best_val", index=False)
        test_eq.to_excel(writer, sheet_name="best_test", index=False)
        train_sel.to_excel(writer, sheet_name="best_train_sel", index=False)
        val_sel.to_excel(writer, sheet_name="best_val_sel", index=False)
        test_sel.to_excel(writer, sheet_name="best_test_sel", index=False)
        if eligible_train is not None:
            _eligibility_to_df(eligible_train).to_excel(writer, sheet_name="eligible_train", index=False)
        if eligible_val is not None:
            _eligibility_to_df(eligible_val).to_excel(writer, sheet_name="eligible_val", index=False)
        if eligible_test is not None:
            _eligibility_to_df(eligible_test).to_excel(writer, sheet_name="eligible_test", index=False)

    out_params = str(args.output_params).strip()
    if not out_params:
        out_params = f"归档_20260106_稳健版/params/u192_monthly_candidate{int(args.candidate_pool_size)}_valSelect_{train_start.date()}_{train_end.date()}_{val_start.date()}_{val_end.date()}_{test_start.date()}_{test_end.date()}_{ts}.json"
    params_obj = {
        "name": f"U{len(universe)}-{args.frequency}-{args.rebalance_timing}-valSelect({args.scenario})",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "universe_source": {"type": "trades_xlsx_all_codes" if bool(args.universe_trades_all) else "custom", "file": str(args.trades)},
        "pool_size": int(args.pool_size),
        "frequency": str(args.frequency),
        "rebalance_timing": str(args.rebalance_timing),
        "portfolio": {
            "mode": str(args.portfolio_mode),
            "cash_annual_rate": float(args.cash_annual_rate),
            "single_side_fee": float(args.single_side_fee),
            "catchup_entry": bool(args.catchup_entry),
        },
        "selection": {
            "core_slots": int(args.core_slots),
            "buffer": int(args.buffer),
            "score_keep_delta": float(args.score_keep_delta),
            "min_hold_rebalances": int(args.min_hold_rebalances),
            "corr_lookback": int(args.corr_lookback),
            "corr_threshold": float(args.corr_threshold),
            "corr_with_core": bool(args.corr_with_core),
            "smooth_window": int(args.smooth),
            "poshold_source": "position_opt_hold",
            "position_hold_threshold": 50.0,
            "strategy_features": {
                "str_lookback_days": int(args.str_lookback_days),
                "str_shrink_k": float(args.str_shrink_k),
                "str_min_trades_tstat": int(args.str_min_trades),
                "elig_min_trades": int(args.elig_min_trades),
            },
            "candidate_pool": {
                "enabled": int(args.candidate_pool_size) > 0,
                "pool_size": int(args.candidate_pool_size),
                "method": str(args.candidate_method),
                "min_trades": int(args.candidate_min_trades),
                "max_stale_days": int(args.candidate_max_stale_days),
                "min_close_obs": int(args.candidate_min_close_obs),
                "min_expect": float(args.candidate_min_expect),
                "min_tstat": float(args.candidate_min_tstat),
                "w_eff": float(args.candidate_w_eff),
                "effectiveness_rank_weights": {
                    "str_mean": float(args.candidate_eff_w_mean),
                    "str_tstat": float(args.candidate_eff_w_tstat),
                    "str_win": float(args.candidate_eff_w_win),
                    "str_n": float(args.candidate_eff_w_n),
                },
            },
            "weights": {k: float(best_weights.get(k, 0.0)) for k in ors.FEATURES},
        },
        "weights_source": {"file": str(out_xlsx), "sheet": "weights"},
        "windows": {
            "train": f"{train_start.date()}..{train_end.date()}",
            "val": f"{val_start.date()}..{val_end.date()}",
            "test": f"{test_start.date()}..{test_end.date()}",
        },
    }
    Path(out_params).write_text(json.dumps(params_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"OK -> {out_xlsx}")
    print(f"OK -> {out_params}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
