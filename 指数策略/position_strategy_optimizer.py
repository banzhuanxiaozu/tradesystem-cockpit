#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
POSITION 策略优化（CLI）

对 4 个指数（创业板50、沪深300、中证500、中证1000）在 2019+ 进行：
1) baseline（原 POSITION）阈值迟滞参数优化
2) “否定之否定”优化模型（ADX 门控 + STDBIAS 条件化 + 权重 + 阈值）的统一参数寻优
3) 输出 markdown 报告 + JSON 结果文件（供 UI 复现）
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime

import pandas as pd

from position_strategy_optimizer_core import (
    DEFAULT_INDEX_SPECS,
    StrategyParams,
    compute_features,
    format_pct,
    load_index_data,
    make_summary_table,
    optimize_baseline_thresholds,
    optimize_universal,
    run_full_backtest_bundle,
    save_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="POSITION 策略优化（2019+，4 指数）")
    p.add_argument("--start", default="2019-01-01", help="回测开始日期（默认 2019-01-01）")
    p.add_argument("--train-end", default="2022-12-31", help="训练结束日期（默认 2022-12-31）")
    p.add_argument("--end", default="", help="回测结束日期（默认空=数据最后一天）")
    p.add_argument("--capital", type=float, default=100000.0, help="初始资金（默认 100000）")
    p.add_argument("--commission", type=float, default=0.001, help="换手手续费（默认 0.001=0.1%%）")
    p.add_argument("--top", type=int, default=30, help="保留前 N 个策略（默认 30）")
    p.add_argument("--out-dir", default="optimizer_results", help="输出目录（相对指数策略目录）")
    p.add_argument("--report-dir", default="optimizer_reports", help="报告目录（相对指数策略目录）")
    return p.parse_args()


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(empty)_"
    show = df.copy()
    for col in ["年化", "回撤"]:
        if col in show.columns:
            show[col] = show[col].apply(lambda x: format_pct(x) if pd.notna(x) else "NA")
    for col in ["夏普", "索提诺", "卡玛"]:
        if col in show.columns:
            show[col] = show[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "NA")
    if "交易次数" in show.columns:
        show["交易次数"] = show["交易次数"].apply(lambda x: f"{x:.0f}" if pd.notna(x) else "NA")
    return show.to_markdown(index=False)


def main() -> int:
    args = parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, args.out_dir)
    report_dir = os.path.join(script_dir, args.report_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    end_date = args.end.strip() or None

    index_name_by_code = {x["code"]: x["name"] for x in DEFAULT_INDEX_SPECS}

    # 1) 加载并计算特征（全历史 -> 之后切片到 2019+）
    data_by_code = {}
    for spec in DEFAULT_INDEX_SPECS:
        code = spec["code"]
        df = load_index_data(code)
        data_by_code[code] = compute_features(df)

    # 2) baseline 阈值优化
    baseline = optimize_baseline_thresholds(
        data_by_code,
        start_date=args.start,
        train_end=args.train_end,
        end_date=end_date,
        initial_capital=args.capital,
        commission_rate=args.commission,
    )

    # 3) 否定之否定：统一参数寻优
    def progress(i, total, last_score):
        if i == total or i % 200 == 0:
            print(f"[优化进度] {i}/{total}  last_objective={last_score:+.4f}")

    optimized = optimize_universal(
        data_by_code,
        start_date=args.start,
        train_end=args.train_end,
        end_date=end_date,
        initial_capital=args.capital,
        commission_rate=args.commission,
        top_n=args.top,
        progress_cb=progress,
    )

    best = optimized.get("best")
    if not best:
        raise RuntimeError("优化未产生结果（best=None）")

    best_params = StrategyParams.from_dict(best["params"])

    # 4) 生成“带曲线”的回测包（仅 best + baseline）
    best_bundle = run_full_backtest_bundle(
        data_by_code,
        params=best_params,
        start_date=args.start,
        end_date=end_date,
        initial_capital=args.capital,
        commission_rate=args.commission,
    )

    # baseline bundle（用原 POSITION_BASELINE score + 优化阈值）
    baseline_bundle = {}
    for code, data in data_by_code.items():
        from position_strategy_optimizer_core import (
            backtest_long_flat,
            generate_position_from_score,
            slice_by_date,
        )

        score = data["POSITION_BASELINE"]
        pos = generate_position_from_score(score, baseline["enter_th"], baseline["exit_th"])
        sliced = slice_by_date(data, start_date=args.start, end_date=end_date)
        pos_s = pos.loc[sliced.index]
        r = backtest_long_flat(sliced, pos_s, initial_capital=args.capital, commission_rate=args.commission)
        curve = r.get("equity_curve", pd.DataFrame())
        curve["score"] = score.loc[sliced.index].values
        baseline_bundle[code] = {
            "thresholds": {"enter_th": baseline["enter_th"], "exit_th": baseline["exit_th"]},
            "metrics": {k: v for k, v in r.items() if k != "equity_curve"},
            "equity_curve": curve,
        }

    # 5) 写 JSON 结果
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(out_dir, f"position_strategy_optimization_{ts}.json")
    result_json = {
        "meta": {
            "timestamp": ts,
            "start": args.start,
            "train_end": args.train_end,
            "end": end_date,
            "capital": args.capital,
            "commission": args.commission,
            "indices": DEFAULT_INDEX_SPECS,
        },
        "baseline": baseline,
        "optimized": optimized,
        "bundles": {
            "baseline": baseline_bundle,
            "best": {k: {"params": v["params"], "metrics": v["metrics"], "equity_curve": v["equity_curve"]} for k, v in best_bundle.items()},
        },
    }
    save_json(result_json, json_path)

    # 6) 写 markdown 报告
    report_path = os.path.join(report_dir, f"position_strategy_optimization_report_{ts}.md")

    baseline_tbl = make_summary_table(baseline["per_index"], index_name_by_code)
    opt_tbl = make_summary_table(best["per_index"], index_name_by_code)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# POSITION 策略优化报告（2019+）\n\n")
        f.write(f"- 生成时间: {ts}\n")
        f.write(f"- 回测区间: {args.start} ~ {end_date or '数据最新'}\n")
        f.write(f"- 训练区间: {args.start} ~ {args.train_end}\n")
        f.write(
            f"- 测试区间: {(pd.to_datetime(args.train_end)+pd.Timedelta(days=1)).strftime('%Y-%m-%d')} ~ {end_date or '数据最新'}\n"
        )
        f.write(f"- 手续费: {args.commission}\n")
        f.write("\n---\n\n")

        f.write("## 1) Baseline（原 POSITION）阈值优化结果\n\n")
        f.write(f"- enter_th={baseline['enter_th']}, exit_th={baseline['exit_th']}\n")
        f.write(
            f"- aggregate_objective={baseline['aggregate'].get('objective', 0.0):+.4f} "
            f"(test_mean={baseline['aggregate'].get('test_objective_mean', 0.0):+.4f}, "
            f"test_min={baseline['aggregate'].get('test_objective_min', 0.0):+.4f})\n\n"
        )
        f.write(md_table(baseline_tbl))
        f.write("\n\n---\n\n")

        f.write("## 2) 否定之否定：ADX 门控 + STDBIAS 条件化（统一参数最优）\n\n")
        f.write(f"- best_params: `{best_params.short_name()}`\n")
        f.write(
            f"- aggregate_objective={best['aggregate'].get('objective', 0.0):+.4f} "
            f"(test_mean={best['aggregate'].get('test_objective_mean', 0.0):+.4f}, "
            f"test_min={best['aggregate'].get('test_objective_min', 0.0):+.4f})\n\n"
        )
        f.write(md_table(opt_tbl))
        f.write("\n\n---\n\n")

        f.write("## 3) 结论与复现\n\n")
        f.write(
            "- 本次优化的核心不是“删指标”，而是让 STDBIAS 在 ADX 低的弱趋势/震荡状态才发挥均值回归作用；"
            "ADX 高时弱化该惩罚/机会，避免趋势中被反复打脸。\n"
        )
        f.write(f"- 结果 JSON: `{json_path}`\n")
        f.write(f"- UI 复现: 运行 `python3 position_strategy_optimizer_ui.py` 并加载上述 JSON\n")

    print("\n=== 完成 ===")
    print(f"JSON:   {json_path}")
    print(f"报告:   {report_path}")
    print(f"最佳参数: {best_params.short_name()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
