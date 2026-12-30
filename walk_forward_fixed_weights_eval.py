"""
Walk-forward 固定权重评估（不重新训练）

用途：
- 已经“训练出一套因子权重”后，希望仅改变候选指数池（例如把因断点剔除的指数加回来）
- 用同一套权重与同一套轮动规则，公平对比不同 universe 的 OOS 表现

输出：
- baseline（全池等权买入信号）：train/test
- fixed_weights（固定轮动权重选池）：train/test
并导出 Excel（equity/sel/summary/weights）
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf


def _parse_codes(s: str) -> List[str]:
    if not str(s).strip():
        return []
    out: List[str] = []
    for part in str(s).split(","):
        c = ors.normalize_index_code(part)
        if c:
            out.append(c)
    return list(dict.fromkeys(out))


def _load_weights_from_params(path: str) -> tuple[Dict[str, float], dict]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    selection = obj.get("selection") or {}
    if not isinstance(selection, dict):
        raise ValueError("params.selection 格式不正确（应为dict）")
    weights = selection.get("weights") or {}
    if not isinstance(weights, dict) or not weights:
        raise ValueError("params.selection.weights 为空或格式不正确")
    weights = {str(k): float(v) for k, v in weights.items()}
    weights = ors.normalize_weights(weights)
    return weights, obj


def _load_universe_from_trades(trades_xlsx: str) -> List[str]:
    df = pd.read_excel(trades_xlsx, usecols=["指数代码"])
    codes = df["指数代码"].dropna().map(ors.normalize_index_code)
    codes = [c for c in codes.astype(str).tolist() if str(c).strip()]
    # keep order stable by sorted unique
    return sorted(dict.fromkeys(codes))


def _eligibility_to_df(eligible: Dict[pd.Timestamp, set[str]]) -> pd.DataFrame:
    rows = []
    for d in sorted(eligible.keys()):
        codes = sorted([str(c) for c in eligible.get(d, set()) if str(c).strip()])
        rows.append({"decision_date": pd.to_datetime(d), "n": int(len(codes)), "candidate_pool": ",".join(codes)})
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Walk-forward 固定权重评估（不重新训练）")
    parser.add_argument("--weights-json", required=True, help="包含 selection.weights 的 params JSON")
    parser.add_argument("--trades", default="交易明细_20260103_211114.xlsx")
    parser.add_argument("--processed-dir", default="指数策略/processed_data")

    parser.add_argument("--universe-trades-all", action="store_true", help="从 trades xlsx 自动提取全部指数代码作为 universe（例如192个）")
    parser.add_argument("--universe", default="", help="直接指定候选池（逗号分隔），优先级高于 --universe-xlsx")
    parser.add_argument("--universe-xlsx", default="", help="从“指数有效性分类”Excel加载候选池")
    parser.add_argument("--universe-sheet", default=ors.DEFAULT_CLASSIFICATION_SHEET)
    parser.add_argument("--universe-expect-min", type=float, default=1.0, help="universe-xlsx筛选：期望值(%%)下限")
    parser.add_argument("--universe-sig", default="有效", help="universe-xlsx筛选：显著性分类标签")
    parser.add_argument("--exclude", default="", help="从候选池排除（逗号分隔）")

    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default="2025-12-31")

    parser.add_argument("--out", default="", help="输出xlsx（默认写到归档目录）")

    # 可选：覆盖 selection 里的关键参数（默认完全沿用 weights-json 内的 selection 配置）
    parser.add_argument("--frequency", default="", choices=["", "quarterly", "monthly"])
    parser.add_argument("--rebalance-timing", default="", choices=["", "period_start", "period_end"])
    parser.add_argument("--pool-size", type=int, default=0)
    parser.add_argument("--core-slots", type=int, default=-1, help=">=0 时覆盖（0=纯轮动；>0=动态核心/卫星）")
    parser.add_argument("--buffer", type=int, default=-1)
    parser.add_argument("--score-keep-delta", type=float, default=-1.0, help=">=0 时覆盖：分差门槛Δ（0=关闭）")
    parser.add_argument("--min-hold-rebalances", type=int, default=-1, help=">=0 时覆盖：每个槽位的最小持有调仓次数（0=关闭）")
    parser.add_argument("--corr-lookback", type=int, default=-1)
    parser.add_argument("--corr-threshold", type=float, default=-1.0)
    parser.add_argument("--corr-with-core", action="store_true", help="覆盖为 True（若不传则沿用weights-json）")
    parser.add_argument("--str-lookback-days", type=int, default=-1, help=">=0 时覆盖：策略有效性因子回看天数（按卖出日滚动）")

    # 动态候选池（TopK）弱过滤：每期先从 universe 中筛出 TopK，再在其中选 4（避免静态Uxx池的未来信息）
    parser.add_argument("--candidate-pool-size", type=int, default=0, help=">0 启用：每期按score取TopK作为候选池（例如30/50）")
    parser.add_argument(
        "--candidate-method",
        default="score",
        choices=["score", "effectiveness", "effectiveness_rank", "hybrid_eff_mom"],
        help="候选池构造方法：score=按全因子加权得分TopK；effectiveness=按有效性阈值过滤+TopK；effectiveness_rank=有效性特征横截面综合评分TopK；hybrid_eff_mom=有效性+动量混合TopK",
    )
    parser.add_argument("--candidate-max-stale-days", type=int, default=10, help="候选池过滤：指标最后日期距asof超过该天数则剔除（0=不检查）")
    parser.add_argument("--candidate-min-score-coverage", type=float, default=0.6, help="候选池过滤：score有效权重覆盖率下限（0=不检查）")
    parser.add_argument("--candidate-min-close-obs", type=int, default=252, help="候选池过滤：历史收盘价最小样本数（0=不检查）")
    parser.add_argument("--candidate-min-trades", type=int, default=15, help="effectiveness方法：最小交易样本数（按卖出日滚动）")
    parser.add_argument("--candidate-min-expect", type=float, default=0.007, help="effectiveness方法：期望值(单笔均值)下限（例如0.007=0.7%）")
    parser.add_argument("--candidate-min-tstat", type=float, default=2.0, help="effectiveness方法：tstat下限（约等价p<0.05）")
    parser.add_argument("--candidate-w-eff", type=float, default=0.65, help="hybrid_eff_mom：有效性分数权重（0~1）")
    parser.add_argument("--candidate-eff-w-mean", type=float, default=0.4, help="effectiveness_rank：str_mean权重")
    parser.add_argument("--candidate-eff-w-tstat", type=float, default=0.3, help="effectiveness_rank：str_tstat权重")
    parser.add_argument("--candidate-eff-w-win", type=float, default=0.2, help="effectiveness_rank：str_win权重")
    parser.add_argument("--candidate-eff-w-n", type=float, default=0.1, help="effectiveness_rank：str_n权重")
    args = parser.parse_args()

    weights, params = _load_weights_from_params(str(args.weights_json))
    sel = params.get("selection") or {}

    # universe
    exclude = set(_parse_codes(str(args.exclude)))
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
    universe = [c for c in universe if c and c not in exclude]
    if len(universe) < 4:
        raise ValueError(f"universe({len(universe)}) 太小")

    # config: default from weights-json
    frequency = str(args.frequency).strip() or str(params.get("frequency", "quarterly"))
    rebalance_timing = str(args.rebalance_timing).strip() or str(params.get("rebalance_timing", "period_end"))
    pool_size = int(args.pool_size) if int(args.pool_size) > 0 else int(params.get("pool_size", 4))

    core_slots = int(sel.get("core_slots", 0))
    if int(args.core_slots) >= 0:
        core_slots = int(args.core_slots)

    buffer = int(sel.get("buffer", 2))
    if int(args.buffer) >= 0:
        buffer = int(args.buffer)

    score_keep_delta = float(sel.get("score_keep_delta", 0.0))
    if float(args.score_keep_delta) >= 0:
        score_keep_delta = float(args.score_keep_delta)

    min_hold_rebalances = int(sel.get("min_hold_rebalances", 0))
    if int(args.min_hold_rebalances) >= 0:
        min_hold_rebalances = int(args.min_hold_rebalances)

    corr_lookback = int(sel.get("corr_lookback", 250))
    if int(args.corr_lookback) > 0:
        corr_lookback = int(args.corr_lookback)

    corr_threshold = float(sel.get("corr_threshold", 0.90))
    if float(args.corr_threshold) > 0:
        corr_threshold = float(args.corr_threshold)

    corr_with_core = bool(sel.get("corr_with_core", False))
    if bool(args.corr_with_core):
        corr_with_core = True

    smooth_window = int(sel.get("smooth_window", 20))
    poshold_source = str(sel.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel.get("position_hold_threshold", 50.0))

    strat = sel.get("strategy_features", {}) if isinstance(sel.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 504))
    if int(args.str_lookback_days) >= 0:
        str_lookback_days = int(args.str_lookback_days)
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    # load data
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=smooth_window,
        poshold_source=poshold_source,
        position_hold_threshold=position_hold_threshold,
    )

    train_start = pd.to_datetime(args.train_start)
    train_end = pd.to_datetime(args.train_end)
    test_start = pd.to_datetime(args.test_start)
    test_end = pd.to_datetime(args.test_end)

    prep_train = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=train_start,
        end_cut=train_end,
        frequency=frequency,
        rebalance_timing=rebalance_timing,
        corr_lookback=corr_lookback,
        smooth_window=smooth_window,
        str_lookback_days=str_lookback_days,
        str_shrink_k=str_shrink_k,
        str_min_trades=str_min_trades,
        elig_min_trades=elig_min_trades,
    )

    prep_test = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=test_start,
        end_cut=test_end,
        frequency=frequency,
        rebalance_timing=rebalance_timing,
        corr_lookback=corr_lookback,
        smooth_window=smooth_window,
        str_lookback_days=str_lookback_days,
        str_shrink_k=str_shrink_k,
        str_min_trades=str_min_trades,
        elig_min_trades=elig_min_trades,
    )

    eligible_override_train: Optional[Dict[pd.Timestamp, set[str]]] = None
    eligible_override_test: Optional[Dict[pd.Timestamp, set[str]]] = None
    if int(args.candidate_pool_size) > 0:
        if str(args.candidate_method) == "hybrid_eff_mom":
            candidate_train = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
                indicators=prep_train.indicators,
                ranked_by_rebalance=prep_train.ranked_by_decision,
                universe=prep_train.universe,
                topk=int(args.candidate_pool_size),
                w_eff=float(args.candidate_w_eff),
                min_trades=int(args.candidate_min_trades),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
            candidate_test = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
                indicators=prep_test.indicators,
                ranked_by_rebalance=prep_test.ranked_by_decision,
                universe=prep_test.universe,
                topk=int(args.candidate_pool_size),
                w_eff=float(args.candidate_w_eff),
                min_trades=int(args.candidate_min_trades),
                max_stale_days=int(args.candidate_max_stale_days),
                min_close_obs=int(args.candidate_min_close_obs),
            )
        elif str(args.candidate_method) == "effectiveness_rank":
            candidate_train = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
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
            candidate_test = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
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
        elif str(args.candidate_method) == "effectiveness":
            candidate_train = ors.build_effectiveness_topk_eligibility_by_rebalance(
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
            candidate_test = ors.build_effectiveness_topk_eligibility_by_rebalance(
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
            candidate_train = ors.build_topk_eligibility_by_rebalance(
                indicators=prep_train.indicators,
                ranked_by_rebalance=prep_train.ranked_by_decision,
                universe=prep_train.universe,
                weights=weights,
                topk=int(args.candidate_pool_size),
                max_stale_days=int(args.candidate_max_stale_days),
                min_score_coverage=float(args.candidate_min_score_coverage),
                min_close_obs=int(args.candidate_min_close_obs),
            )
            candidate_test = ors.build_topk_eligibility_by_rebalance(
                indicators=prep_test.indicators,
                ranked_by_rebalance=prep_test.ranked_by_decision,
                universe=prep_test.universe,
                weights=weights,
                topk=int(args.candidate_pool_size),
                max_stale_days=int(args.candidate_max_stale_days),
                min_score_coverage=float(args.candidate_min_score_coverage),
                min_close_obs=int(args.candidate_min_close_obs),
            )

        # 可与 min_trades 弱过滤叠加（默认 elig_min_trades=0 -> prep.*.eligible_by_decision 为空，不影响）
        def _merge(base: Dict[pd.Timestamp, set[str]], extra: Dict[pd.Timestamp, set[str]]) -> Dict[pd.Timestamp, set[str]]:
            if not base:
                return extra
            out: Dict[pd.Timestamp, set[str]] = {}
            for d, s in extra.items():
                s2 = set(s)
                allow = base.get(pd.to_datetime(d))
                if allow:
                    s2 = s2.intersection(set(allow))
                out[pd.to_datetime(d)] = s2
            return out

        eligible_override_train = _merge(prep_train.eligible_by_decision, candidate_train)
        eligible_override_test = _merge(prep_test.eligible_by_decision, candidate_test)

    # simulate fixed weights (dynamic core => core_codes empty but core_slots>0)
    core_codes: List[str] = []
    train_eq, train_sel, train_met, train_trades, train_turnover = wf.simulate_with_weights(
        prep=prep_train,
        weights=weights,
        pool_size=pool_size,
        core_codes=core_codes,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        eligible_by_rebalance_override=eligible_override_train,
    )

    test_eq, test_sel, test_met, test_trades, test_turnover = wf.simulate_with_weights(
        prep=prep_test,
        weights=weights,
        pool_size=pool_size,
        core_codes=core_codes,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        eligible_by_rebalance_override=eligible_override_test,
    )

    summary = pd.DataFrame(
        [
            {
                "scenario": "baseline",
                "window": "train",
                "cagr": float(prep_train.base_metrics.get("cagr", np.nan)),
                "max_drawdown": float(prep_train.base_metrics.get("max_drawdown", np.nan)),
                "calmar": float(prep_train.base_metrics.get("calmar", np.nan)),
                "max_tuw_days": float(prep_train.base_metrics.get("max_tuw_days", np.nan)),
                "recovery_days_from_trough": float(prep_train.base_metrics.get("recovery_days_from_trough", np.nan)),
                "trades": int(prep_train.base_trades),
                "turnover_per_rebalance": np.nan,
            },
            {
                "scenario": "baseline",
                "window": "test",
                "cagr": float(prep_test.base_metrics.get("cagr", np.nan)),
                "max_drawdown": float(prep_test.base_metrics.get("max_drawdown", np.nan)),
                "calmar": float(prep_test.base_metrics.get("calmar", np.nan)),
                "max_tuw_days": float(prep_test.base_metrics.get("max_tuw_days", np.nan)),
                "recovery_days_from_trough": float(prep_test.base_metrics.get("recovery_days_from_trough", np.nan)),
                "trades": int(prep_test.base_trades),
                "turnover_per_rebalance": np.nan,
            },
            {
                "scenario": "fixed_weights",
                "window": "train",
                "cagr": float(train_met.get("cagr", np.nan)),
                "max_drawdown": float(train_met.get("max_drawdown", np.nan)),
                "calmar": float(train_met.get("calmar", np.nan)),
                "max_tuw_days": float(train_met.get("max_tuw_days", np.nan)),
                "recovery_days_from_trough": float(train_met.get("recovery_days_from_trough", np.nan)),
                "trades": int(train_trades),
                "turnover_per_rebalance": float(train_turnover),
            },
            {
                "scenario": "fixed_weights",
                "window": "test",
                "cagr": float(test_met.get("cagr", np.nan)),
                "max_drawdown": float(test_met.get("max_drawdown", np.nan)),
                "calmar": float(test_met.get("calmar", np.nan)),
                "max_tuw_days": float(test_met.get("max_tuw_days", np.nan)),
                "recovery_days_from_trough": float(test_met.get("recovery_days_from_trough", np.nan)),
                "trades": int(test_trades),
                "turnover_per_rebalance": float(test_turnover),
            },
        ]
    )

    weights_df = pd.DataFrame([{"feature": k, "weight": float(weights.get(k, 0.0))} for k in ors.FEATURES])

    out_path = str(args.out).strip()
    if not out_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"归档_20260105_稳健版/xlsx/walk_forward_fixedWeights_{len(universe)}_{frequency}_{rebalance_timing}_{ts}.xlsx"

    config_rows = [
        {"weights_json": str(args.weights_json)},
        {"universe_n": len(universe), "frequency": frequency, "rebalance_timing": rebalance_timing, "pool_size": pool_size},
        {
            "core_slots": core_slots,
            "buffer": buffer,
            "score_keep_delta": score_keep_delta,
            "min_hold_rebalances": min_hold_rebalances,
            "corr_lookback": corr_lookback,
            "corr_threshold": corr_threshold,
            "corr_with_core": corr_with_core,
        },
        {"smooth_window": smooth_window, "poshold_source": poshold_source, "position_hold_threshold": position_hold_threshold},
        {"str_lookback_days": str_lookback_days, "str_shrink_k": str_shrink_k, "str_min_trades": str_min_trades, "elig_min_trades": elig_min_trades},
        {
            "candidate_method": str(args.candidate_method),
            "candidate_pool_size": int(args.candidate_pool_size),
            "candidate_max_stale_days": int(args.candidate_max_stale_days),
            "candidate_min_score_coverage": float(args.candidate_min_score_coverage),
            "candidate_min_close_obs": int(args.candidate_min_close_obs),
            "candidate_min_trades": int(args.candidate_min_trades),
            "candidate_min_expect": float(args.candidate_min_expect),
            "candidate_min_tstat": float(args.candidate_min_tstat),
            "candidate_w_eff": float(args.candidate_w_eff),
            "candidate_eff_w_mean": float(args.candidate_eff_w_mean),
            "candidate_eff_w_tstat": float(args.candidate_eff_w_tstat),
            "candidate_eff_w_win": float(args.candidate_eff_w_win),
            "candidate_eff_w_n": float(args.candidate_eff_w_n),
        },
        {"train": f"{train_start.date()}..{train_end.date()}", "test": f"{test_start.date()}..{test_end.date()}"},
    ]
    config = pd.DataFrame(config_rows)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        config.to_excel(writer, sheet_name="config", index=False)
        pd.DataFrame({"code": universe}).to_excel(writer, sheet_name="universe", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        weights_df.to_excel(writer, sheet_name="weights", index=False)
        prep_train.base_equity.to_excel(writer, sheet_name="baseline_train", index=False)
        prep_test.base_equity.to_excel(writer, sheet_name="baseline_test", index=False)
        train_eq.to_excel(writer, sheet_name="fixed_train", index=False)
        test_eq.to_excel(writer, sheet_name="fixed_test", index=False)
        train_sel.to_excel(writer, sheet_name="fixed_train_sel", index=False)
        test_sel.to_excel(writer, sheet_name="fixed_test_sel", index=False)
        if eligible_override_train is not None:
            _eligibility_to_df(eligible_override_train).to_excel(writer, sheet_name="eligible_train", index=False)
        if eligible_override_test is not None:
            _eligibility_to_df(eligible_override_test).to_excel(writer, sheet_name="eligible_test", index=False)

    print(f"OK -> {out_path}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
