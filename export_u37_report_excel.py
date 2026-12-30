"""
导出 U37 轮动策略报告（用户查看用）

包含：
1) 当前 U37 的选基规则（含权重）
2) 每个周期（季度）选池变化：代码 + 名称 + 增删
3) 2022年以来净值（MTM口径）数据

数据来源：
- 轮动回测结果：walk_forward_fixed_weights_eval.py 输出的 xlsx
- 指数名称：指数有效性分类_*.xlsx（sheet=全部指数）
- 权重与关键参数：weights_json（params/*.json）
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


def parse_codes(s: object) -> List[str]:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    text = str(s).strip()
    if not text:
        return []
    out: List[str] = []
    for part in text.split(","):
        c = ors.normalize_index_code(part)
        if c:
            out.append(c)
    return list(dict.fromkeys(out))


def load_name_map(classification_xlsx: str, sheet: str = "全部指数") -> Dict[str, str]:
    df = pd.read_excel(classification_xlsx, sheet_name=sheet, usecols=["指数代码", "指数名称"])
    df["code"] = df["指数代码"].map(ors.normalize_index_code)
    df["name"] = df["指数名称"].astype(str)
    df = df.dropna(subset=["code", "name"]).copy()
    return {str(r["code"]): str(r["name"]) for _, r in df.iterrows() if str(r["code"]).strip()}


def codes_to_names(codes: List[str], name_map: Dict[str, str]) -> List[str]:
    return [name_map.get(c, "") for c in codes]


def join_codes(codes: List[str]) -> str:
    return ",".join([c for c in codes if c])


def join_names(names: List[str]) -> str:
    return ",".join([n for n in names if n])


def compute_next_pool_asof(
    *,
    asof: pd.Timestamp,
    universe: List[str],
    weights: Dict[str, float],
    selection_cfg: dict,
    prev_core: List[str],
    prev_satellite: List[str],
    trades_xlsx: str,
    processed_dir: str,
) -> List[str]:
    """
    用“无锁仓”近似来计算下一期选池（用于展示）：
    - 复用 optimize_rotation_score 的横截面打分与 buffer 逻辑
    - prev_core/prev_satellite 用于 buffer 的“尽量保留上一期”
    """
    trades_all = ors.load_trades(trades_xlsx, universe=universe)
    indicators = ors.load_indicators(processed_dir, universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(selection_cfg.get("smooth_window", 20)),
        poshold_source=str(selection_cfg.get("poshold_source", "position_opt_hold")),
        position_hold_threshold=float(selection_cfg.get("position_hold_threshold", 50.0)),
    )

    # strategy features at asof
    strat = selection_cfg.get("strategy_features", {}) if isinstance(selection_cfg.get("strategy_features", {}), dict) else {}
    strat_feats = ors.compute_strategy_features_by_rebalance(
        trades=trades_all,
        rebalance_dates=[pd.to_datetime(asof)],
        universe=universe,
        lookback_days=int(strat.get("str_lookback_days", 504)),
        shrink_k=float(strat.get("str_shrink_k", 10.0)),
        min_trades=int(strat.get("str_min_trades_tstat", 5)),
    )

    indicator_features = [f for f in ors.FEATURES if not f.startswith("str_")]
    snap = ors.snapshot_features(indicators, asof, universe, features=indicator_features)
    sf = strat_feats.get(pd.to_datetime(asof))
    if sf is not None and not sf.empty:
        snap = snap.join(sf, how="left")
    ranked = ors.rank_cross_section(snap, ors.FEATURE_DIRECTIONS)
    scores = ors.weighted_score(ranked, weights)

    corr = ors.compute_corr_matrix(
        indicators,
        asof,
        lookback=int(selection_cfg.get("corr_lookback", 250)),
        codes=universe,
    )

    pool_size = int(selection_cfg.get("pool_size", 4)) if int(selection_cfg.get("pool_size", 4)) > 0 else 4
    core_slots = int(selection_cfg.get("core_slots", 0))
    buffer = int(selection_cfg.get("buffer", 0))
    corr_threshold = float(selection_cfg.get("corr_threshold", 0.90))
    corr_with_core = bool(selection_cfg.get("corr_with_core", False))

    core_scores = {c: float(scores.get(c, -1e9)) for c in universe}
    core_sel = ors.select_with_buffer(
        scores=core_scores,
        k=max(0, min(core_slots, pool_size)),
        locked=[],
        prev_free=list(prev_core),
        corr=corr,
        corr_threshold=corr_threshold,
        buffer=buffer,
    )
    core_sel = list(dict.fromkeys([str(c) for c in core_sel]))
    core_set = set(core_sel)

    sat_k = int(pool_size) - int(core_slots)
    sat_sel: List[str] = []
    if sat_k > 0:
        eligible_sat = [c for c in universe if c not in core_set]
        sat_scores = {c: float(scores.get(c, -1e9)) for c in eligible_sat}
        sat_sel = ors.select_with_buffer(
            scores=sat_scores,
            k=sat_k,
            locked=[],
            prev_free=list(prev_satellite),
            corr=corr,
            corr_threshold=corr_threshold,
            buffer=buffer,
            corr_anchor=core_sel if corr_with_core else None,
        )
        sat_sel = list(dict.fromkeys([str(c) for c in sat_sel]))

    selected = list(dict.fromkeys(core_sel + sat_sel))[:pool_size]
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="导出 U37 轮动策略报告（规则/周期变化/净值）")
    parser.add_argument(
        "--source-xlsx",
        default="归档_20260105_稳健版/xlsx/walk_forward_fixedWeights_U37_withGaps_period_end_core3_buffer8_corrWithCore.xlsx",
        help="固定权重walk-forward结果xlsx（U37）",
    )
    parser.add_argument(
        "--sel-sheet",
        default="",
        help="选池明细sheet名（可选；默认自动探测：fixed_test_sel/baseline_test_sel/BA_test_sel）",
    )
    parser.add_argument(
        "--equity-sheet",
        default="",
        help="净值sheet名（可选；默认自动探测：fixed_test/baseline_test_eq/BA_test_eq）",
    )
    parser.add_argument(
        "--weights-json",
        default="归档_20260105_稳健版/params/u29_nogap_period_end_core3_buffer8_corrWithCore_no_sac_cagr.json",
        help="包含 selection.weights 的 params JSON（当前U37沿用该权重）",
    )
    parser.add_argument(
        "--classification-xlsx",
        default="归档_20260105_稳健版/xlsx/指数有效性分类_20260104_061444.xlsx",
        help="指数有效性分类Excel（用于代码->名称映射 & U37定义）",
    )
    parser.add_argument("--classification-sheet", default="全部指数")
    parser.add_argument("--trades", default="交易明细_20260103_211114.xlsx")
    parser.add_argument("--processed-dir", default="指数策略/processed_data")
    parser.add_argument("--start", default="2022-01-01", help="导出起始日（净值/周期从该日后开始）")
    parser.add_argument("--end", default="2025-12-31", help="导出结束日")
    parser.add_argument("--out", default="", help="输出xlsx（默认写到归档目录）")
    args = parser.parse_args()

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    name_map = load_name_map(str(args.classification_xlsx), sheet=str(args.classification_sheet))

    # 读取权重与规则参数
    params = json.loads(Path(str(args.weights_json)).read_text(encoding="utf-8"))
    selection_cfg = params.get("selection") or {}
    if not isinstance(selection_cfg, dict):
        raise RuntimeError("weights_json.selection 不是dict")
    weights = selection_cfg.get("weights") or {}
    if not isinstance(weights, dict) or not weights:
        raise RuntimeError("weights_json.selection.weights 为空")
    weights = ors.normalize_weights({str(k): float(v) for k, v in weights.items()})

    # U37 universe（定义：expect>1.0 且 显著性=有效）
    universe = ors.load_universe_from_effectiveness_xlsx(
        str(args.classification_xlsx),
        sheet=str(args.classification_sheet),
        expect_min=1.0,
        sig_label="有效",
    )
    uni_df = pd.DataFrame({"code": universe, "name": codes_to_names(universe, name_map)})

    xl = pd.ExcelFile(str(args.source_xlsx))

    sel_sheet = str(args.sel_sheet).strip()
    if not sel_sheet:
        for cand in ["fixed_test_sel", "baseline_test_sel", "BA_test_sel"]:
            if cand in xl.sheet_names:
                sel_sheet = cand
                break
    if not sel_sheet:
        raise RuntimeError("无法在 source-xlsx 中找到选池sheet（请用 --sel-sheet 显式指定）")

    equity_sheet = str(args.equity_sheet).strip()
    if not equity_sheet:
        for cand in ["fixed_test", "baseline_test_eq", "BA_test_eq"]:
            if cand in xl.sheet_names:
                equity_sheet = cand
                break
    if not equity_sheet:
        raise RuntimeError("无法在 source-xlsx 中找到净值sheet（请用 --equity-sheet 显式指定）")

    # 周期选池变化：来自 source-xlsx
    sel_df = pd.read_excel(str(args.source_xlsx), sheet_name=sel_sheet)
    sel_df["date"] = pd.to_datetime(sel_df["date"])
    sel_df["decision_date"] = pd.to_datetime(sel_df["decision_date"])
    sel_df = sel_df[(sel_df["date"] >= start) & (sel_df["date"] <= end)].copy()
    sel_df = sel_df.sort_values("date").reset_index(drop=True)

    period_rows = []
    holdings_rows = []
    prev_selected: List[str] = []

    for _, r in sel_df.iterrows():
        period_start = pd.to_datetime(r["date"])
        decision_date = pd.to_datetime(r["decision_date"])

        core_codes = parse_codes(r.get("core"))
        sat_codes = parse_codes(r.get("satellite"))
        selected_codes = parse_codes(r.get("selected"))

        # 防御：有时 selected 里会包含未补零的代码
        if not selected_codes:
            selected_codes = list(dict.fromkeys(core_codes + sat_codes))

        core_names = codes_to_names(core_codes, name_map)
        sat_names = codes_to_names(sat_codes, name_map)
        selected_names = codes_to_names(selected_codes, name_map)

        added = [c for c in selected_codes if c not in set(prev_selected)]
        removed = [c for c in prev_selected if c not in set(selected_codes)]

        period_rows.append(
            {
                "period_start": period_start.date().isoformat(),
                "decision_date": decision_date.date().isoformat(),
                "core_codes": join_codes(core_codes),
                "core_names": join_names(core_names),
                "satellite_codes": join_codes(sat_codes),
                "satellite_names": join_names(sat_names),
                "selected_codes": join_codes(selected_codes),
                "selected_names": join_names(selected_names),
                "added_codes": join_codes(added),
                "added_names": join_names(codes_to_names(added, name_map)),
                "removed_codes": join_codes(removed),
                "removed_names": join_names(codes_to_names(removed, name_map)),
                "turnover": float(len(set(prev_selected).symmetric_difference(set(selected_codes))) / 2.0) if prev_selected else float(len(selected_codes)),
            }
        )

        for c in core_codes:
            holdings_rows.append(
                {
                    "period_start": period_start.date().isoformat(),
                    "decision_date": decision_date.date().isoformat(),
                    "role": "core",
                    "code": c,
                    "name": name_map.get(c, ""),
                }
            )
        for c in sat_codes:
            holdings_rows.append(
                {
                    "period_start": period_start.date().isoformat(),
                    "decision_date": decision_date.date().isoformat(),
                    "role": "satellite",
                    "code": c,
                    "name": name_map.get(c, ""),
                }
            )

        prev_selected = list(selected_codes)

    periods_df = pd.DataFrame(period_rows)
    holdings_df = pd.DataFrame(holdings_rows)

    # 2022+ 净值（MTM）
    equity_df = pd.read_excel(str(args.source_xlsx), sheet_name=equity_sheet)
    equity_df["date"] = pd.to_datetime(equity_df["date"])
    equity_df = equity_df[(equity_df["date"] >= start) & (equity_df["date"] <= end)].copy()
    equity_df["equity"] = pd.to_numeric(equity_df["equity"], errors="coerce")
    equity_df = equity_df.dropna(subset=["equity"]).sort_values("date").reset_index(drop=True)
    if not equity_df.empty:
        equity_df["drawdown"] = equity_df["equity"] / equity_df["equity"].cummax() - 1.0
    else:
        equity_df["drawdown"] = pd.Series(dtype=float)

    # 规则说明（清晰版）
    rules = []
    rules.append(("generated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    rules.append(("source_xlsx", str(args.source_xlsx)))
    rules.append(("weights_json", str(args.weights_json)))
    rules.append(("universe_definition", "从“指数有效性分类”筛：期望值(%)>1.0 且 显著性分类=有效（U37）"))
    rules.append(("universe_size", str(len(universe))))
    rules.append(("frequency", str(params.get("frequency", "quarterly"))))
    rules.append(("rebalance_timing", str(params.get("rebalance_timing", "period_end"))))
    rules.append(("pool_size", str(params.get("pool_size", 4))))
    rules.append(("core_slots", str(selection_cfg.get("core_slots", ""))))
    rules.append(("buffer", str(selection_cfg.get("buffer", ""))))
    rules.append(("score_keep_delta", str(selection_cfg.get("score_keep_delta", ""))))
    rules.append(("min_hold_rebalances", str(selection_cfg.get("min_hold_rebalances", ""))))
    rules.append(("corr_lookback", str(selection_cfg.get("corr_lookback", ""))))
    rules.append(("corr_threshold", str(selection_cfg.get("corr_threshold", ""))))
    rules.append(("corr_with_core", str(bool(selection_cfg.get("corr_with_core", False)))))
    rules.append(("smooth_window", str(selection_cfg.get("smooth_window", ""))))
    rules.append(("poshold_source", str(selection_cfg.get("poshold_source", ""))))
    rules.append(("position_hold_threshold", str(selection_cfg.get("position_hold_threshold", ""))))
    strat = selection_cfg.get("strategy_features", {}) if isinstance(selection_cfg.get("strategy_features", {}), dict) else {}
    rules.append(("str_lookback_days", str(strat.get("str_lookback_days", ""))))
    rules.append(("str_shrink_k", str(strat.get("str_shrink_k", ""))))
    rules.append(("str_min_trades_tstat", str(strat.get("str_min_trades_tstat", ""))))
    rules.append(("elig_min_trades", str(strat.get("elig_min_trades", ""))))
    rules.append(("score_method", "各因子做横截面分位数rank->[0,1]，按权重加权平均；crowding/vol60为反向因子"))
    rules.append(("export_window", f"{start.date().isoformat()}..{end.date().isoformat()}"))

    # 可选：给出 asof=2025-12-31 的下一季度（无锁仓近似）选池
    try:
        prev_core = parse_codes(sel_df.iloc[-1]["core"]) if not sel_df.empty else []
        prev_sat = parse_codes(sel_df.iloc[-1]["satellite"]) if not sel_df.empty else []
        next_sel = compute_next_pool_asof(
            asof=pd.Timestamp("2025-12-31"),
            universe=universe,
            weights=weights,
            selection_cfg={
                **selection_cfg,
                "pool_size": int(params.get("pool_size", 4)),
            },
            prev_core=prev_core,
            prev_satellite=prev_sat,
            trades_xlsx=str(args.trades),
            processed_dir=str(args.processed_dir),
        )
        rules.append(("asof_2025_12_31_next_pool_codes(no_lock)", join_codes(next_sel)))
        rules.append(("asof_2025_12_31_next_pool_names(no_lock)", join_names(codes_to_names(next_sel, name_map))))
    except Exception:
        pass

    rules_df = pd.DataFrame(rules, columns=["key", "value"])

    weights_df = pd.DataFrame(
        [
            {
                "feature": f,
                "direction": int(ors.FEATURE_DIRECTIONS.get(f, +1)),
                "weight": float(weights.get(f, 0.0)),
                "weight_pct": float(weights.get(f, 0.0)) * 100.0,
            }
            for f in ors.FEATURES
        ]
    )

    out_path = str(args.out).strip()
    if not out_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"归档_20260105_稳健版/xlsx/U37_规则_周期变化_净值2022plus_{ts}.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        rules_df.to_excel(writer, sheet_name="rules", index=False)
        weights_df.to_excel(writer, sheet_name="weights", index=False)
        uni_df.to_excel(writer, sheet_name="universe", index=False)
        periods_df.to_excel(writer, sheet_name="period_changes", index=False)
        holdings_df.to_excel(writer, sheet_name="period_holdings", index=False)
        equity_df.to_excel(writer, sheet_name="equity_2022plus", index=False)

    print(f"OK -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
