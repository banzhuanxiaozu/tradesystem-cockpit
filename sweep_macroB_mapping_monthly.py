"""
宏观B（趋势流动性比例×KAMA）参与“轮动粘性参数”的训练期选参（月度版）

目的：
- 不改 14 因子权重（固定 weights），只让宏观 m(t) 动态调：
  - buffer
  - score_keep_delta
  - min_hold_rebalances
- 在训练窗（默认 2019-2021）挑选“最佳宏观映射参数”，再在测试窗（默认 2022-2025）冻结验证。

输出：
- Excel：全量 sweep 结果（含 train/test 指标）+ 最佳方案的净值/选池/动态参数表。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import analyze_trend_liquidity_ratio_integration as tl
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


def _metric(met: Dict[str, float], key: str) -> float:
    return float(met.get(key, np.nan))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--params", required=True, help="包含 universe/weights/selection 的 params JSON（建议为月度基准参数）")
    p.add_argument("--trades", default="交易明细_20260103_211114.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")

    p.add_argument("--trend-liquidity", default="总量策略/data/market_indicators/trend_liquidity_ratio_latest.pkl")
    p.add_argument("--trend-liquidity-kama", default="总量策略/data/market_indicators/trend_liquidity_ratio_kama_latest.pkl")

    p.add_argument("--train-start", default="2019-01-01")
    p.add_argument("--train-end", default="2021-12-31")
    p.add_argument("--test-start", default="2022-01-01")
    p.add_argument("--test-end", default="2025-12-31")

    # kama_regime thresholds
    p.add_argument("--kama-low-z-list", default="-0.8", help="例如 -1.0,-0.8,-0.6")
    p.add_argument("--kama-high-z-list", default="0.8", help="例如 0.6,0.8,1.0")
    p.add_argument("--kama-slope-days-list", default="20", help="例如 10,20,40")

    # B mapping params
    p.add_argument("--b-centers", default="0.5,1.0")
    p.add_argument("--b-buffer-amps", default="-4,0,4")
    p.add_argument("--b-delta-amps", default="-0.07,0,0.07")
    p.add_argument("--b-minhold-amps", default="0,1,2,3")

    p.add_argument("--top", type=int, default=50)
    p.add_argument("--out", default="")
    args = p.parse_args()

    params, weights = _load_params(str(args.params))
    sel = params.get("selection") or {}
    universe = [str(c) for c in (params.get("universe") or [])]
    if len(universe) < 4:
        raise ValueError("params.universe 太小")

    frequency = str(params.get("frequency", "monthly"))
    rebalance_timing = str(params.get("rebalance_timing", "period_end"))
    pool_size = int(params.get("pool_size", 4))
    core_slots = int(sel.get("core_slots", 3))
    corr_with_core = bool(sel.get("corr_with_core", True))
    corr_lookback = int(sel.get("corr_lookback", 120))
    corr_threshold = float(sel.get("corr_threshold", 0.90))

    buffer_base = int(sel.get("buffer", 0))
    delta_base = float(sel.get("score_keep_delta", 0.0))
    min_hold_base = int(sel.get("min_hold_rebalances", 0))

    smooth_window = int(sel.get("smooth_window", 20))
    poshold_source = str(sel.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel.get("position_hold_threshold", 50.0))
    strat = sel.get("strategy_features", {}) if isinstance(sel.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 504))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    # data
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

    # baseline (no macro)
    base_train_eq, base_train_sel, base_train_met, base_train_trades, base_train_turn, _ = tl.simulate_rotation(
        prep=prep_train,
        weights=weights,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer_base,
        score_keep_delta=delta_base,
        min_hold_rebalances=min_hold_base,
    )
    base_test_eq, base_test_sel, base_test_met, base_test_trades, base_test_turn, _ = tl.simulate_rotation(
        prep=prep_test,
        weights=weights,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer_base,
        score_keep_delta=delta_base,
        min_hold_rebalances=min_hold_base,
    )

    ratio = tl.load_series(str(args.trend_liquidity))
    kama = tl.load_series(str(args.trend_liquidity_kama))

    centers = _parse_float_list(str(args.b_centers))
    buffer_amps = _parse_int_list(str(args.b_buffer_amps))
    delta_amps = _parse_float_list(str(args.b_delta_amps))
    minhold_amps = _parse_int_list(str(args.b_minhold_amps))
    low_z_list = _parse_float_list(str(args.kama_low_z_list))
    high_z_list = _parse_float_list(str(args.kama_high_z_list))
    slope_days_list = _parse_int_list(str(args.kama_slope_days_list))

    rows: List[dict] = []

    for low_z in low_z_list:
        for high_z in high_z_list:
            for slope_days in slope_days_list:
                macro_m_daily, _ = tl.build_macro_m_kama_regime(
                    ratio=ratio,
                    kama=kama,
                    low_z=float(low_z),
                    high_z=float(high_z),
                    slope_days=int(slope_days),
                )
                m_train = tl.asof_align(macro_m_daily, prep_train.decision_dates)
                m_test = tl.asof_align(macro_m_daily, prep_test.decision_dates)

                for center in centers:
                    for b_amp in buffer_amps:
                        for d_amp in delta_amps:
                            for mh_amp in minhold_amps:
                                b_buf_tr, b_del_tr, b_mh_tr, _ = tl.build_dynamic_params(
                                    prep_train.decision_dates,
                                    m_train,
                                    base_buffer=buffer_base,
                                    base_delta=delta_base,
                                    buffer_amp=int(b_amp),
                                    delta_amp=float(d_amp),
                                    center=float(center),
                                    base_min_hold=min_hold_base,
                                    min_hold_amp=int(mh_amp),
                                )
                                b_buf_te, b_del_te, b_mh_te, _ = tl.build_dynamic_params(
                                    prep_test.decision_dates,
                                    m_test,
                                    base_buffer=buffer_base,
                                    base_delta=delta_base,
                                    buffer_amp=int(b_amp),
                                    delta_amp=float(d_amp),
                                    center=float(center),
                                    base_min_hold=min_hold_base,
                                    min_hold_amp=int(mh_amp),
                                )

                                _, _, met_tr, tr_tr, to_tr, _ = tl.simulate_rotation(
                                    prep=prep_train,
                                    weights=weights,
                                    pool_size=pool_size,
                                    core_slots=core_slots,
                                    corr_with_core=corr_with_core,
                                    corr_lookback=corr_lookback,
                                    corr_threshold=corr_threshold,
                                    buffer=buffer_base,
                                    score_keep_delta=delta_base,
                                    min_hold_rebalances=min_hold_base,
                                    buffer_by_decision=b_buf_tr,
                                    delta_by_decision=b_del_tr,
                                    min_hold_by_decision=b_mh_tr,
                                )
                                _, _, met_te, tr_te, to_te, _ = tl.simulate_rotation(
                                    prep=prep_test,
                                    weights=weights,
                                    pool_size=pool_size,
                                    core_slots=core_slots,
                                    corr_with_core=corr_with_core,
                                    corr_lookback=corr_lookback,
                                    corr_threshold=corr_threshold,
                                    buffer=buffer_base,
                                    score_keep_delta=delta_base,
                                    min_hold_rebalances=min_hold_base,
                                    buffer_by_decision=b_buf_te,
                                    delta_by_decision=b_del_te,
                                    min_hold_by_decision=b_mh_te,
                                )

                                rows.append(
                                    {
                                        "kama_low_z": float(low_z),
                                        "kama_high_z": float(high_z),
                                        "kama_slope_days": int(slope_days),
                                        "b_center": float(center),
                                        "b_buffer_amp": int(b_amp),
                                        "b_delta_amp": float(d_amp),
                                        "b_minhold_amp": int(mh_amp),
                                        "train_cagr": _metric(met_tr, "cagr"),
                                        "train_max_drawdown": _metric(met_tr, "max_drawdown"),
                                        "train_calmar": _metric(met_tr, "calmar"),
                                        "train_trades": int(tr_tr),
                                        "train_turnover": float(to_tr),
                                        "test_cagr": _metric(met_te, "cagr"),
                                        "test_max_drawdown": _metric(met_te, "max_drawdown"),
                                        "test_calmar": _metric(met_te, "calmar"),
                                        "test_trades": int(tr_te),
                                        "test_turnover": float(to_te),
                                    }
                                )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("sweep 结果为空（检查参数）")

    # choose best by TRAIN calmar (no look-ahead)
    by_train = df.sort_values(["train_calmar", "train_cagr", "train_trades"], ascending=[False, False, True]).reset_index(drop=True)
    best = by_train.iloc[0].to_dict()

    # rerun best to dump details
    macro_m_best, macro_table = tl.build_macro_m_kama_regime(
        ratio=ratio,
        kama=kama,
        low_z=float(best["kama_low_z"]),
        high_z=float(best["kama_high_z"]),
        slope_days=int(best["kama_slope_days"]),
    )
    m_train_best = tl.asof_align(macro_m_best, prep_train.decision_dates)
    m_test_best = tl.asof_align(macro_m_best, prep_test.decision_dates)

    b_buf_tr, b_del_tr, b_mh_tr, b_params_train = tl.build_dynamic_params(
        prep_train.decision_dates,
        m_train_best,
        base_buffer=buffer_base,
        base_delta=delta_base,
        buffer_amp=int(best["b_buffer_amp"]),
        delta_amp=float(best["b_delta_amp"]),
        center=float(best["b_center"]),
        base_min_hold=min_hold_base,
        min_hold_amp=int(best["b_minhold_amp"]),
    )
    b_buf_te, b_del_te, b_mh_te, b_params_test = tl.build_dynamic_params(
        prep_test.decision_dates,
        m_test_best,
        base_buffer=buffer_base,
        base_delta=delta_base,
        buffer_amp=int(best["b_buffer_amp"]),
        delta_amp=float(best["b_delta_amp"]),
        center=float(best["b_center"]),
        base_min_hold=min_hold_base,
        min_hold_amp=int(best["b_minhold_amp"]),
    )

    best_train_eq, best_train_sel, best_train_met, best_train_trades, best_train_turn, _ = tl.simulate_rotation(
        prep=prep_train,
        weights=weights,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer_base,
        score_keep_delta=delta_base,
        min_hold_rebalances=min_hold_base,
        buffer_by_decision=b_buf_tr,
        delta_by_decision=b_del_tr,
        min_hold_by_decision=b_mh_tr,
    )
    best_test_eq, best_test_sel, best_test_met, best_test_trades, best_test_turn, _ = tl.simulate_rotation(
        prep=prep_test,
        weights=weights,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer_base,
        score_keep_delta=delta_base,
        min_hold_rebalances=min_hold_base,
        buffer_by_decision=b_buf_te,
        delta_by_decision=b_del_te,
        min_hold_by_decision=b_mh_te,
    )

    summary = pd.DataFrame(
        [
            {
                "variant": "baseline",
                "window": "train",
                "cagr": _metric(base_train_met, "cagr"),
                "max_drawdown": _metric(base_train_met, "max_drawdown"),
                "calmar": _metric(base_train_met, "calmar"),
                "trades": int(base_train_trades),
                "turnover_per_rebalance": float(base_train_turn),
            },
            {
                "variant": "baseline",
                "window": "test",
                "cagr": _metric(base_test_met, "cagr"),
                "max_drawdown": _metric(base_test_met, "max_drawdown"),
                "calmar": _metric(base_test_met, "calmar"),
                "trades": int(base_test_trades),
                "turnover_per_rebalance": float(base_test_turn),
            },
            {
                "variant": "B_tuned(best_by_train_calmar)",
                "window": "train",
                "cagr": _metric(best_train_met, "cagr"),
                "max_drawdown": _metric(best_train_met, "max_drawdown"),
                "calmar": _metric(best_train_met, "calmar"),
                "trades": int(best_train_trades),
                "turnover_per_rebalance": float(best_train_turn),
            },
            {
                "variant": "B_tuned(best_by_train_calmar)",
                "window": "test",
                "cagr": _metric(best_test_met, "cagr"),
                "max_drawdown": _metric(best_test_met, "max_drawdown"),
                "calmar": _metric(best_test_met, "calmar"),
                "trades": int(best_test_trades),
                "turnover_per_rebalance": float(best_test_turn),
            },
        ]
    )

    out = str(args.out).strip()
    if not out:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = f"归档_20260106_稳健版/xlsx/macroB_tuned_mapping_monthly_{ts}.xlsx"

    config = pd.DataFrame(
        [
            {
                "params": str(args.params),
                "frequency": frequency,
                "rebalance_timing": rebalance_timing,
                "pool_size": pool_size,
                "core_slots": core_slots,
                "corr_lookback": corr_lookback,
                "corr_threshold": corr_threshold,
                "corr_with_core": corr_with_core,
                "buffer_base": buffer_base,
                "delta_base": delta_base,
                "min_hold_base": min_hold_base,
                "kama_low_z_list": str(args.kama_low_z_list),
                "kama_high_z_list": str(args.kama_high_z_list),
                "kama_slope_days_list": str(args.kama_slope_days_list),
                "b_centers": str(args.b_centers),
                "b_buffer_amps": str(args.b_buffer_amps),
                "b_delta_amps": str(args.b_delta_amps),
                "b_minhold_amps": str(args.b_minhold_amps),
                "train_window": f"{train_start.date()}..{train_end.date()}",
                "test_window": f"{test_start.date()}..{test_end.date()}",
                "best_by_train_calmar": json.dumps(best, ensure_ascii=False),
            }
        ]
    )

    best_df = pd.DataFrame([best])

    with pd.ExcelWriter(out, engine="openpyxl") as w:
        config.to_excel(w, sheet_name="config", index=False)
        summary.to_excel(w, sheet_name="summary", index=False)
        by_train.head(int(args.top)).to_excel(w, sheet_name="top_by_train_calmar", index=False)
        df.sort_values(["test_calmar", "test_cagr"], ascending=[False, False]).head(int(args.top)).to_excel(
            w, sheet_name="top_by_test_calmar(lookahead)", index=False
        )
        df.to_excel(w, sheet_name="all_results", index=False)
        best_df.to_excel(w, sheet_name="best_params", index=False)

        b_params_train.to_excel(w, sheet_name="best_B_params_train", index=False)
        b_params_test.to_excel(w, sheet_name="best_B_params_test", index=False)

        base_train_eq.to_excel(w, sheet_name="baseline_train_eq", index=False)
        base_test_eq.to_excel(w, sheet_name="baseline_test_eq", index=False)
        best_train_eq.to_excel(w, sheet_name="bestB_train_eq", index=False)
        best_test_eq.to_excel(w, sheet_name="bestB_test_eq", index=False)

        base_test_sel.to_excel(w, sheet_name="baseline_test_sel", index=False)
        best_test_sel.to_excel(w, sheet_name="bestB_test_sel", index=False)

        if macro_table is not None and not macro_table.empty:
            macro_table.reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="macro", index=False)

    print(f"OK -> {out}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

