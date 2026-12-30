"""
U37 月度轮动参数网格搜索（固定因子权重，不重新训练）

目标：
- 在相同 universe/weights 的前提下，仅调整：
  - buffer
  - score_keep_delta
  - corr_lookback / corr_threshold
  - min_hold_rebalances（可选：实现“月度打分更新 + 最小持有期”的混合方案）

输出：
- Excel：全量结果、Pareto 前沿、Top 组合、以及最佳组合的净值/选池明细（train/test）
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf


def _parse_int_list(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def _parse_float_list(s: str) -> List[float]:
    out: List[float] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    return out


def _load_params(path: str) -> Tuple[dict, Dict[str, float]]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    sel = obj.get("selection") or {}
    weights = sel.get("weights") or {}
    if not isinstance(weights, dict) or not weights:
        raise ValueError("params.selection.weights 为空或格式不正确")
    weights = {str(k): float(v) for k, v in weights.items()}
    weights = ors.normalize_weights(weights)
    return obj, weights


def _metric_get(met: Dict[str, float], key: str) -> float:
    v = float(met.get(key, np.nan))
    return v


def run_grid(
    *,
    params_path: str,
    trades_xlsx: str,
    processed_dir: str,
    frequency: str,
    rebalance_timing: str,
    corr_lookbacks: List[int],
    corr_thresholds: List[float],
    buffers: List[int],
    deltas: List[float],
    min_holds: List[int],
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
) -> Tuple[pd.DataFrame, dict]:
    params, weights = _load_params(params_path)
    universe = [str(c) for c in (params.get("universe") or [])]
    if len(universe) < 4:
        raise ValueError("params.universe 太小")

    sel = params.get("selection") or {}
    pool_size = int(params.get("pool_size", 4))
    core_slots = int(sel.get("core_slots", 3))
    corr_with_core = bool(sel.get("corr_with_core", True))

    smooth_window = int(sel.get("smooth_window", 20))
    poshold_source = str(sel.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel.get("position_hold_threshold", 50.0))

    strat = sel.get("strategy_features", {}) if isinstance(sel.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 504))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    # data (load once)
    trades_all_global = ors.load_trades(trades_xlsx, universe=universe)
    indicators = ors.load_indicators(processed_dir, universe)
    ors.add_derived_features(
        indicators,
        smooth_window=smooth_window,
        poshold_source=poshold_source,
        position_hold_threshold=position_hold_threshold,
    )

    train_start_ts = pd.to_datetime(train_start)
    train_end_ts = pd.to_datetime(train_end)
    test_start_ts = pd.to_datetime(test_start)
    test_end_ts = pd.to_datetime(test_end)

    rows: List[dict] = []

    for corr_lookback in corr_lookbacks:
        prep_train = wf.prepare_window(
            trades_all_global=trades_all_global,
            indicators=indicators,
            universe=universe,
            start_cut=train_start_ts,
            end_cut=train_end_ts,
            frequency=frequency,
            rebalance_timing=rebalance_timing,
            corr_lookback=int(corr_lookback),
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
            start_cut=test_start_ts,
            end_cut=test_end_ts,
            frequency=frequency,
            rebalance_timing=rebalance_timing,
            corr_lookback=int(corr_lookback),
            smooth_window=smooth_window,
            str_lookback_days=str_lookback_days,
            str_shrink_k=str_shrink_k,
            str_min_trades=str_min_trades,
            elig_min_trades=elig_min_trades,
        )

        for corr_threshold in corr_thresholds:
            for buffer in buffers:
                for delta in deltas:
                    for min_hold in min_holds:
                        # train
                        _, _, met_tr, trades_tr, turn_tr = wf.simulate_with_weights(
                            prep=prep_train,
                            weights=weights,
                            pool_size=pool_size,
                            core_codes=[],
                            core_slots=core_slots,
                            corr_with_core=corr_with_core,
                            corr_lookback=int(corr_lookback),
                            corr_threshold=float(corr_threshold),
                            buffer=int(buffer),
                            score_keep_delta=float(delta),
                            min_hold_rebalances=int(min_hold),
                        )

                        # test
                        _, _, met_te, trades_te, turn_te = wf.simulate_with_weights(
                            prep=prep_test,
                            weights=weights,
                            pool_size=pool_size,
                            core_codes=[],
                            core_slots=core_slots,
                            corr_with_core=corr_with_core,
                            corr_lookback=int(corr_lookback),
                            corr_threshold=float(corr_threshold),
                            buffer=int(buffer),
                            score_keep_delta=float(delta),
                            min_hold_rebalances=int(min_hold),
                        )

                        rows.append(
                            {
                                "frequency": frequency,
                                "rebalance_timing": rebalance_timing,
                                "corr_lookback": int(corr_lookback),
                                "corr_threshold": float(corr_threshold),
                                "buffer": int(buffer),
                                "score_keep_delta": float(delta),
                                "min_hold_rebalances": int(min_hold),
                                "train_cagr": _metric_get(met_tr, "cagr"),
                                "train_max_drawdown": _metric_get(met_tr, "max_drawdown"),
                                "train_calmar": _metric_get(met_tr, "calmar"),
                                "train_max_tuw_days": _metric_get(met_tr, "max_tuw_days"),
                                "train_recovery_days": _metric_get(met_tr, "recovery_days_from_trough"),
                                "train_trades": int(trades_tr),
                                "train_turnover": float(turn_tr),
                                "test_cagr": _metric_get(met_te, "cagr"),
                                "test_max_drawdown": _metric_get(met_te, "max_drawdown"),
                                "test_calmar": _metric_get(met_te, "calmar"),
                                "test_max_tuw_days": _metric_get(met_te, "max_tuw_days"),
                                "test_recovery_days": _metric_get(met_te, "recovery_days_from_trough"),
                                "test_trades": int(trades_te),
                                "test_turnover": float(turn_te),
                            }
                        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("无结果（请检查参数与数据）")

    # multi-objective (test window)
    df2, norm_cols = ors.add_multiobjective_scores(
        df,
        objectives={
            "test_cagr": True,
            "test_max_drawdown": True,
            "test_trades": False,
            "test_turnover": False,
        },
    )

    meta = {
        "params": params_path,
        "trades": trades_xlsx,
        "processed_dir": processed_dir,
        "universe_n": len(universe),
        "pool_size": pool_size,
        "core_slots": core_slots,
        "corr_with_core": corr_with_core,
        "smooth_window": smooth_window,
        "poshold_source": poshold_source,
        "position_hold_threshold": position_hold_threshold,
        "str_lookback_days": str_lookback_days,
        "str_shrink_k": str_shrink_k,
        "str_min_trades_tstat": str_min_trades,
        "elig_min_trades": elig_min_trades,
        "train_window": f"{train_start}..{train_end}",
        "test_window": f"{test_start}..{test_end}",
        "norm_cols": ",".join(norm_cols),
    }
    return df2, meta


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--params", required=True, help="包含 universe/weights/selection 的 params JSON")
    p.add_argument("--trades", default="交易明细_20260103_211114.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")

    p.add_argument("--train-start", default="2019-01-01")
    p.add_argument("--train-end", default="2021-12-31")
    p.add_argument("--test-start", default="2022-01-01")
    p.add_argument("--test-end", default="2025-12-31")

    p.add_argument("--frequency", default="monthly", choices=["monthly", "quarterly"])
    p.add_argument("--rebalance-timing", default="period_end", choices=["period_start", "period_end"])

    p.add_argument("--corr-lookbacks", default="120,250")
    p.add_argument("--corr-thresholds", default="0.85,0.90,0.95")
    p.add_argument("--buffers", default="0,2,4,6,8")
    p.add_argument("--deltas", default="0,0.03,0.05,0.07,0.10")
    p.add_argument("--min-holds", default="0,3", help="例如 0,3 表示同时跑纯月度与min_hold=3的混合方案")

    p.add_argument("--top", type=int, default=40)
    p.add_argument("--out", default="")
    args = p.parse_args()

    df, meta = run_grid(
        params_path=str(args.params),
        trades_xlsx=str(args.trades),
        processed_dir=str(args.processed_dir),
        frequency=str(args.frequency),
        rebalance_timing=str(args.rebalance_timing),
        corr_lookbacks=_parse_int_list(str(args.corr_lookbacks)),
        corr_thresholds=_parse_float_list(str(args.corr_thresholds)),
        buffers=_parse_int_list(str(args.buffers)),
        deltas=_parse_float_list(str(args.deltas)),
        min_holds=_parse_int_list(str(args.min_holds)),
        train_start=str(args.train_start),
        train_end=str(args.train_end),
        test_start=str(args.test_start),
        test_end=str(args.test_end),
    )

    # Pareto: maximize test_cagr, minimize test_trades
    pareto = ors.pareto_front_2d(df, x="test_trades", y="test_cagr", maximize_x=False, maximize_y=True)

    # ranking views
    by_cagr = df.sort_values(["test_cagr", "test_trades"], ascending=[False, True]).reset_index(drop=True)
    by_momin = df.sort_values(["mo_min", "test_cagr"], ascending=[False, False]).reset_index(drop=True)

    out = str(args.out).strip()
    if not out:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = f"归档_20260106_稳健版/xlsx/u37_monthly_gridsearch_{ts}.xlsx"

    # pick “best” by mo_min (更均衡)
    best = by_momin.iloc[0].to_dict()

    # rerun best to dump equity/selection
    params, weights = _load_params(str(args.params))
    universe = [str(c) for c in (params.get("universe") or [])]
    sel = params.get("selection") or {}
    pool_size = int(params.get("pool_size", 4))
    core_slots = int(sel.get("core_slots", 3))
    corr_with_core = bool(sel.get("corr_with_core", True))
    smooth_window = int(sel.get("smooth_window", 20))
    poshold_source = str(sel.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel.get("position_hold_threshold", 50.0))
    strat = sel.get("strategy_features", {}) if isinstance(sel.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 504))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=smooth_window,
        poshold_source=poshold_source,
        position_hold_threshold=position_hold_threshold,
    )

    train_start_ts = pd.to_datetime(args.train_start)
    train_end_ts = pd.to_datetime(args.train_end)
    test_start_ts = pd.to_datetime(args.test_start)
    test_end_ts = pd.to_datetime(args.test_end)

    prep_train = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=train_start_ts,
        end_cut=train_end_ts,
        frequency=str(args.frequency),
        rebalance_timing=str(args.rebalance_timing),
        corr_lookback=int(best["corr_lookback"]),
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
        start_cut=test_start_ts,
        end_cut=test_end_ts,
        frequency=str(args.frequency),
        rebalance_timing=str(args.rebalance_timing),
        corr_lookback=int(best["corr_lookback"]),
        smooth_window=smooth_window,
        str_lookback_days=str_lookback_days,
        str_shrink_k=str_shrink_k,
        str_min_trades=str_min_trades,
        elig_min_trades=elig_min_trades,
    )

    best_train_eq, best_train_sel, best_train_met, best_train_trades, best_train_turn = wf.simulate_with_weights(
        prep=prep_train,
        weights=weights,
        pool_size=pool_size,
        core_codes=[],
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=int(best["corr_lookback"]),
        corr_threshold=float(best["corr_threshold"]),
        buffer=int(best["buffer"]),
        score_keep_delta=float(best["score_keep_delta"]),
        min_hold_rebalances=int(best["min_hold_rebalances"]),
    )
    best_test_eq, best_test_sel, best_test_met, best_test_trades, best_test_turn = wf.simulate_with_weights(
        prep=prep_test,
        weights=weights,
        pool_size=pool_size,
        core_codes=[],
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=int(best["corr_lookback"]),
        corr_threshold=float(best["corr_threshold"]),
        buffer=int(best["buffer"]),
        score_keep_delta=float(best["score_keep_delta"]),
        min_hold_rebalances=int(best["min_hold_rebalances"]),
    )

    config = pd.DataFrame([meta | {"best_key": "mo_min"}])
    best_row = pd.DataFrame([best])
    best_summary = pd.DataFrame(
        [
            {
                "window": "train",
                "cagr": float(best_train_met.get("cagr", np.nan)),
                "max_drawdown": float(best_train_met.get("max_drawdown", np.nan)),
                "calmar": float(best_train_met.get("calmar", np.nan)),
                "trades": int(best_train_trades),
                "turnover_per_rebalance": float(best_train_turn),
            },
            {
                "window": "test",
                "cagr": float(best_test_met.get("cagr", np.nan)),
                "max_drawdown": float(best_test_met.get("max_drawdown", np.nan)),
                "calmar": float(best_test_met.get("calmar", np.nan)),
                "trades": int(best_test_trades),
                "turnover_per_rebalance": float(best_test_turn),
            },
        ]
    )

    with pd.ExcelWriter(out, engine="openpyxl") as w:
        config.to_excel(w, sheet_name="config", index=False)
        by_cagr.head(int(args.top)).to_excel(w, sheet_name="top_by_cagr", index=False)
        by_momin.head(int(args.top)).to_excel(w, sheet_name="top_by_mo_min", index=False)
        pareto.to_excel(w, sheet_name="pareto_cagr_vs_trades", index=False)
        df.to_excel(w, sheet_name="all_results", index=False)
        best_row.to_excel(w, sheet_name="best_params", index=False)
        best_summary.to_excel(w, sheet_name="best_summary", index=False)
        best_train_eq.to_excel(w, sheet_name="best_train_eq", index=False)
        best_test_eq.to_excel(w, sheet_name="best_test_eq", index=False)
        best_train_sel.to_excel(w, sheet_name="best_train_sel", index=False)
        best_test_sel.to_excel(w, sheet_name="best_test_sel", index=False)

    print(f"OK -> {out}")
    print("best (mo_min):")
    print(best_summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

