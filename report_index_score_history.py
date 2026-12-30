"""
导出“指定指数”的打分/排名历史（用于解释：为什么某些指数没被选中、什么时候打分高）。

核心口径：复用 optimize_rotation_score.py 的因子与横截面打分方法
- 读取 params JSON（含 weights + selection 配置 + universe）
- 读取 processed_data 指标，构建衍生特征（mom/vol/poshold 等）
- 在每个调仓决策日（period_end/period_start）做横截面 rank -> 加权得分

输出：Excel（默认按季度、2019-01-01..2025-12-31）
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd

import optimize_rotation_score as ors


def _parse_codes(s: str) -> List[str]:
    if not str(s).strip():
        return []
    out: List[str] = []
    for part in str(s).split(","):
        c = ors.normalize_index_code(part)
        if c:
            out.append(c)
    # stable unique
    return list(dict.fromkeys(out))


def main() -> None:
    parser = argparse.ArgumentParser(description="导出指定指数的打分/排名历史（按调仓决策日）")
    parser.add_argument("--params", required=True, help="参数JSON（含 weights / universe / selection 配置）")
    parser.add_argument("--targets", required=True, help="目标指数（逗号分隔），如：980017,990001,H30007,H30184")
    parser.add_argument("--exclude", default="", help="排除指数（逗号分隔），如：399006,399673,399102,399293,399296")
    parser.add_argument("--trades", default="交易明细_20260103_211114.xlsx", help="交易明细Excel")
    parser.add_argument("--processed-dir", default="指数策略/processed_data", help="processed_data目录")
    parser.add_argument("--frequency", default="quarterly", choices=["monthly", "quarterly"], help="调仓频率")
    parser.add_argument("--timing", default="period_end", choices=["period_start", "period_end"], help="调仓时点口径")
    parser.add_argument("--start", default="2019-01-01", help="统计起始（以“周期起始日”过滤）")
    parser.add_argument("--end", default="2025-12-31", help="统计结束（以“周期起始日”过滤）")
    parser.add_argument("--out", default="", help="输出xlsx路径（默认写到归档目录）")
    args = parser.parse_args()

    params = json.loads(Path(str(args.params)).read_text(encoding="utf-8"))

    universe = [ors.normalize_index_code(c) for c in params.get("universe", [])]
    universe = [c for c in universe if c]
    if not universe:
        raise RuntimeError("params.universe 为空")

    targets = _parse_codes(str(args.targets))
    if not targets:
        raise RuntimeError("--targets 为空")

    exclude = set(_parse_codes(str(args.exclude)))
    universe = [c for c in universe if c not in exclude]
    targets = [c for c in targets if c in set(universe)]
    if not targets:
        raise RuntimeError("targets 在 universe 过滤后为空（请检查 exclude / targets）")

    selection = params.get("selection") or {}
    weights = (selection.get("weights") or {}) if isinstance(selection, dict) else {}
    if not weights:
        raise RuntimeError("params.selection.weights 为空")

    smooth_window = int(selection.get("smooth_window", 20))
    poshold_source = str(selection.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(selection.get("position_hold_threshold", 50.0))

    trades_all = ors.load_trades(str(args.trades), universe=universe)
    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=smooth_window,
        poshold_source=poshold_source,
        position_hold_threshold=position_hold_threshold,
    )

    master_dates: List[pd.Timestamp] = []
    for code in universe:
        master_dates.extend(pd.to_datetime(indicators[code].index).tolist())
    master_dates = sorted(pd.to_datetime(pd.Index(master_dates).unique()).tolist())
    if not master_dates:
        raise RuntimeError("master_dates 为空（processed_data可能不完整）")

    start_to_decision = ors.build_period_start_to_decision(
        master_dates=master_dates,
        frequency=str(args.frequency),
        timing=str(args.timing),
    )
    if not start_to_decision:
        raise RuntimeError("无法构造周期调仓映射（frequency/timing不匹配？）")

    start_cut = pd.to_datetime(str(args.start))
    end_cut = pd.to_datetime(str(args.end))
    period_starts = sorted([d for d in start_to_decision.keys() if start_cut <= d <= end_cut])
    if not period_starts:
        raise RuntimeError("过滤后无 period_starts（请检查 --start/--end）")

    decision_dates = sorted(pd.to_datetime(pd.Index([start_to_decision[d] for d in period_starts]).unique()).tolist())

    str_cfg = selection.get("strategy_features", {}) if isinstance(selection, dict) else {}
    strat_feats = ors.compute_strategy_features_by_rebalance(
        trades=trades_all,
        rebalance_dates=decision_dates,
        universe=universe,
        lookback_days=int(str_cfg.get("str_lookback_days", 504)),
        shrink_k=float(str_cfg.get("str_shrink_k", 10.0)),
        min_trades=int(str_cfg.get("str_min_trades_tstat", 5)),
    )

    indicator_features = [f for f in ors.FEATURES if not f.startswith("str_")]

    rows = []
    for period_start in period_starts:
        asof = pd.to_datetime(start_to_decision[pd.to_datetime(period_start)])
        snap = ors.snapshot_features(indicators, asof, universe, features=indicator_features)
        strat = strat_feats.get(pd.to_datetime(asof))
        if strat is not None and not strat.empty:
            snap = snap.join(strat, how="left")
        ranked = ors.rank_cross_section(snap, ors.FEATURE_DIRECTIONS)
        scores = ors.weighted_score(ranked, weights)
        s = pd.Series(scores).sort_values(ascending=False)
        if s.empty:
            continue
        top4 = list(s.head(4).index)
        top10 = list(s.head(10).index)
        for code in targets:
            if code not in s.index:
                continue
            rows.append(
                {
                    "decision_date": asof.date().isoformat(),
                    "next_period_start": pd.to_datetime(period_start).date().isoformat(),
                    "code": code,
                    "score": float(s[code]),
                    "rank": int(s.index.get_loc(code) + 1),
                    "in_top4": bool(code in top4),
                    "in_top10": bool(code in top10),
                    "top4": ",".join(top4),
                    "top10": ",".join(top10),
                }
            )

    by_target = pd.DataFrame(rows)
    if by_target.empty:
        raise RuntimeError("没有输出任何记录（targets可能没有指标数据）")

    def _summarize(sub: pd.DataFrame) -> pd.Series:
        ranks = pd.to_numeric(sub["rank"], errors="coerce").dropna()
        return pd.Series(
            {
                "n_periods": int(len(ranks)),
                "mean_rank": float(ranks.mean()) if len(ranks) else pd.NA,
                "median_rank": float(ranks.median()) if len(ranks) else pd.NA,
                "best_rank": int(ranks.min()) if len(ranks) else pd.NA,
                "worst_rank": int(ranks.max()) if len(ranks) else pd.NA,
                "top4_cnt": int((ranks <= 4).sum()) if len(ranks) else pd.NA,
                "top10_cnt": int((ranks <= 10).sum()) if len(ranks) else pd.NA,
            }
        )

    rank_summary = by_target.groupby("code", as_index=False).apply(_summarize, include_groups=False)
    top4_hits = by_target[by_target["in_top4"]].sort_values(["decision_date", "code"]).reset_index(drop=True)

    out_path = str(args.out).strip()
    if not out_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"归档_20260105_稳健版/xlsx/目标指数打分历史_{ts}.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        pd.DataFrame(
            [
                {"params": str(args.params), "targets": str(args.targets), "exclude": str(args.exclude)},
                {"frequency": str(args.frequency), "timing": str(args.timing), "start": str(args.start), "end": str(args.end)},
            ]
        ).to_excel(writer, sheet_name="meta", index=False)
        pd.DataFrame({"code": universe}).to_excel(writer, sheet_name="universe", index=False)
        by_target.to_excel(writer, sheet_name="by_target", index=False)
        rank_summary.to_excel(writer, sheet_name="rank_summary", index=False)
        top4_hits.to_excel(writer, sheet_name="top4_hits", index=False)

    print(f"OK -> {out_path}")


if __name__ == "__main__":
    main()

