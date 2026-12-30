#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于「交易明细 + 买点周线 TREND_STATE/ADX」生成可筛选的统计报告（Excel）。

输入通常来自：
1) export_trend_segment_trades_gt20pct.py（导出全量交易，--use-next-open 可选）
2) annotate_trades_with_weekly_trend_adx.py（补齐周线字段）

本脚本会：
- 在 trades 表里追加派生列（回吐/兑现比例/ADX分箱/年份等）
- 追加实际收益率分箱（>=5% 起，每10%一档，>=85% 合并）
- 输出多张统计/透视表
- 输出若干预设过滤情景的对比（仅基于交易层面统计）
"""

from __future__ import annotations

import argparse
import os
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd


def _to_numeric(df: pd.DataFrame, columns: Iterable[str]) -> None:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def _safe_mean(series: pd.Series) -> float:
    if series is None:
        return float("nan")
    series = pd.to_numeric(series, errors="coerce")
    if series.dropna().empty:
        return float("nan")
    return float(series.mean())


def _safe_median(series: pd.Series) -> float:
    if series is None:
        return float("nan")
    series = pd.to_numeric(series, errors="coerce")
    if series.dropna().empty:
        return float("nan")
    return float(series.median())


def _win_loss_expectancy(trades: pd.DataFrame) -> dict:
    """基于收益率(%) 计算胜率/盈亏均值/期望收益。"""
    if trades is None or trades.empty or "收益率(%)" not in trades.columns:
        return {
            "win_rate(%)": float("nan"),
            "avg_win_return(%)": float("nan"),
            "avg_loss_return(%)": float("nan"),
            "expectancy(%)": float("nan"),
        }

    r = pd.to_numeric(trades["收益率(%)"], errors="coerce")
    if r.dropna().empty:
        return {
            "win_rate(%)": float("nan"),
            "avg_win_return(%)": float("nan"),
            "avg_loss_return(%)": float("nan"),
            "expectancy(%)": float("nan"),
        }

    win_mask = r > 0
    win_rate = float(win_mask.mean())
    avg_win = float(r[win_mask].mean()) if win_mask.any() else 0.0
    avg_loss = float(r[~win_mask].mean()) if (~win_mask).any() else 0.0
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss
    return {
        "win_rate(%)": win_rate * 100,
        "avg_win_return(%)": avg_win,
        "avg_loss_return(%)": avg_loss,
        "expectancy(%)": expectancy,
    }


def _group_win_loss_stats(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    if df is None or df.empty or group_col not in df.columns:
        return pd.DataFrame()

    def _calc(group: pd.DataFrame) -> pd.Series:
        stats = _win_loss_expectancy(group)
        return pd.Series(stats)

    return df.groupby(group_col, dropna=False, observed=False).apply(_calc, include_groups=False).reset_index()


def _adx_1pt_report(df: pd.DataFrame, adx_col: str = "买入周线ADX", start: int = 15, end: int = 30) -> pd.DataFrame:
    """ADX 从 start 到 end（整数）逐1分箱统计胜率/盈亏/期望。区间为 [a,a+1)。"""
    if df is None or df.empty or adx_col not in df.columns or "收益率(%)" not in df.columns:
        return pd.DataFrame()

    data = df[[adx_col, "收益率(%)"]].copy()
    data[adx_col] = pd.to_numeric(data[adx_col], errors="coerce")
    data["收益率(%)"] = pd.to_numeric(data["收益率(%)"], errors="coerce")
    data = data.dropna(subset=[adx_col, "收益率(%)"])
    if data.empty:
        return pd.DataFrame()

    total = float(len(data))
    rows: list[dict] = []
    for a in range(int(start), int(end) + 1):
        sub = data[(data[adx_col] >= a) & (data[adx_col] < (a + 1))]
        if sub.empty:
            rows.append(
                {
                    "ADX区间": f"{a}-{a+1}",
                    "交易次数": 0,
                    "交易占比": 0.0,
                    "胜率(%)": float("nan"),
                    "盈利均值(%)": float("nan"),
                    "亏损均值(%)": float("nan"),
                    "盈利预期(%)": float("nan"),
                }
            )
            continue

        r = pd.to_numeric(sub["收益率(%)"], errors="coerce")
        win = r[r > 0]
        lose = r[r <= 0]
        win_rate = float((r > 0).mean())
        avg_win = float(win.mean()) if not win.empty else 0.0
        avg_lose = float(lose.mean()) if not lose.empty else 0.0
        expectancy = win_rate * avg_win + (1 - win_rate) * avg_lose

        rows.append(
            {
                "ADX区间": f"{a}-{a+1}",
                "交易次数": int(len(sub)),
                "交易占比": float(len(sub) / total),
                "胜率(%)": win_rate * 100,
                "盈利均值(%)": avg_win,
                "亏损均值(%)": avg_lose,
                "盈利预期(%)": expectancy,
            }
        )
    return pd.DataFrame(rows)


def _scenario_metrics(trades: pd.DataFrame, scenario_name: str, scenario_desc: str) -> dict:
    wl = _win_loss_expectancy(trades)
    metrics: dict = {
        "scenario": scenario_name,
        "desc": scenario_desc,
        "trades": int(len(trades)),
        "indices": int(trades["指数代码"].nunique()) if "指数代码" in trades.columns else 0,
        "win_rate(%)": wl["win_rate(%)"],
        "avg_win_return(%)": wl["avg_win_return(%)"],
        "avg_loss_return(%)": wl["avg_loss_return(%)"],
        "expectancy(%)": wl["expectancy(%)"],
        "avg_return(%)": _safe_mean(trades.get("收益率(%)")),
        "median_return(%)": _safe_median(trades.get("收益率(%)")),
        "avg_max_return(%)": _safe_mean(trades.get("最大收益率(%)")),
        "median_max_return(%)": _safe_median(trades.get("最大收益率(%)")),
        "avg_weekly_adx": _safe_mean(trades.get("买入周线ADX")),
        "median_weekly_adx": _safe_median(trades.get("买入周线ADX")),
    }

    if "最大收益率(%)" in trades.columns:
        for thr in (20, 30, 40, 50, 60, 80, 100):
            col = f"P(max>={thr}%)"
            metrics[col] = float((trades["最大收益率(%)"] >= thr).mean() * 100) if len(trades) else float("nan")

    # 以指数为单位做复利因子（仅用于粗略对比；忽略空仓期间对时间的影响）
    if "指数代码" in trades.columns and "收益率(%)" in trades.columns and len(trades):
        sub = trades[["指数代码", "收益率(%)"]].copy()
        sub["r"] = pd.to_numeric(sub["收益率(%)"], errors="coerce") / 100.0
        sub = sub.dropna(subset=["指数代码", "r"])
        if not sub.empty:
            def _factor(s: pd.Series) -> float:
                values = s.to_numpy(dtype=float)
                # log1p for stability
                return float(np.exp(np.log1p(values).sum()))

            factors = sub.groupby("指数代码")["r"].apply(_factor)
            metrics["index_factor_mean"] = float(factors.mean())
            metrics["index_factor_median"] = float(factors.median())
            metrics["index_profitable_rate(%)"] = float((factors > 1.0).mean() * 100)
        else:
            metrics["index_factor_mean"] = float("nan")
            metrics["index_factor_median"] = float("nan")
            metrics["index_profitable_rate(%)"] = float("nan")

    return metrics


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="输入 trades_with_weekly.xlsx 路径")
    parser.add_argument("--output", required=True, help="输出报告 Excel 路径")
    args = parser.parse_args(list(argv) if argv is not None else None)

    in_path = os.path.abspath(args.input)
    out_path = os.path.abspath(args.output)
    if not os.path.exists(in_path):
        raise SystemExit(f"输入文件不存在: {in_path}")

    df = pd.read_excel(in_path)

    # 标准化类型
    if "指数代码" in df.columns:
        df["指数代码"] = df["指数代码"].astype(str)

    _to_numeric(
        df,
        [
            "收益率(%)",
            "最大收益率(%)",
            "买入周线趋势状态",
            "买入周线ADX",
            "买入周线ADX_CHANGE",
            "买入周线下行趋势",
        ],
    )
    if "买入日期" in df.columns:
        df["买入日期"] = pd.to_datetime(df["买入日期"], errors="coerce")
        df["buy_year"] = df["买入日期"].dt.year

    # 派生列
    if "最大收益率(%)" in df.columns and "收益率(%)" in df.columns:
        df["回吐(%)"] = df["最大收益率(%)"] - df["收益率(%)"]
        mask = df["最大收益率(%)"] > 0
        df.loc[mask, "兑现比例"] = df.loc[mask, "收益率(%)"] / df.loc[mask, "最大收益率(%)"]

    if "收益率(%)" in df.columns:
        df["盈利"] = df["收益率(%)"] > 0

        # 实际收益率分箱（5%以上每10%一档，85%以上合并）
        ret_bins = [-np.inf, 5, 15, 25, 35, 45, 55, 65, 75, 85, np.inf]
        ret_labels = ["<5", "5-15", "15-25", "25-35", "35-45", "45-55", "55-65", "65-75", "75-85", ">=85"]
        df["收益率分箱"] = pd.cut(df["收益率(%)"], bins=ret_bins, labels=ret_labels, right=False)

    # ADX 分箱
    if "买入周线ADX" in df.columns:
        bins = [-np.inf, 10, 15, 20, 25, 30, 35, 40, 45, 50, np.inf]
        labels = ["<=10", "10-15", "15-20", "20-25", "25-30", "30-35", "35-40", "40-45", "45-50", ">50"]
        df["买入周线ADX分箱"] = pd.cut(df["买入周线ADX"], bins=bins, labels=labels)

    # 汇总统计
    overall = pd.DataFrame([_scenario_metrics(df, "baseline_all", "所有交易（不做周线过滤）")])

    trend_stats = pd.DataFrame()
    if "买入周线趋势状态" in df.columns:
        trend_stats = (
            df.groupby("买入周线趋势状态", dropna=False)
            .agg(
                trades=("指数代码", "size"),
                indices=("指数代码", "nunique"),
                avg_weekly_adx=("买入周线ADX", "mean"),
                med_weekly_adx=("买入周线ADX", "median"),
                avg_return=("收益率(%)", "mean"),
                med_return=("收益率(%)", "median"),
                avg_max_return=("最大收益率(%)", "mean"),
                med_max_return=("最大收益率(%)", "median"),
                avg_drawback=("回吐(%)", "mean"),
                med_drawback=("回吐(%)", "median"),
                avg_capture=("兑现比例", "mean"),
                med_capture=("兑现比例", "median"),
            )
            .reset_index()
            .sort_values("trades", ascending=False)
        )
        extra = _group_win_loss_stats(df, "买入周线趋势状态")
        if not extra.empty:
            trend_stats = trend_stats.merge(extra, on="买入周线趋势状态", how="left")

    adx_stats = pd.DataFrame()
    if "买入周线ADX分箱" in df.columns:
        adx_stats = (
            df.groupby("买入周线ADX分箱", observed=True)
            .agg(
                trades=("指数代码", "size"),
                indices=("指数代码", "nunique"),
                avg_return=("收益率(%)", "mean"),
                med_return=("收益率(%)", "median"),
                avg_max_return=("最大收益率(%)", "mean"),
                med_max_return=("最大收益率(%)", "median"),
                avg_drawback=("回吐(%)", "mean"),
                med_drawback=("回吐(%)", "median"),
                avg_capture=("兑现比例", "mean"),
                med_capture=("兑现比例", "median"),
            )
            .reset_index()
        )
        extra = _group_win_loss_stats(df, "买入周线ADX分箱")
        if not extra.empty:
            adx_stats = adx_stats.merge(extra, on="买入周线ADX分箱", how="left")

    pivot_counts = pd.DataFrame()
    pivot_avg_ret = pd.DataFrame()
    pivot_avg_max = pd.DataFrame()
    pivot_win_rate = pd.DataFrame()
    if "买入周线趋势状态" in df.columns and "买入周线ADX分箱" in df.columns:
        pivot_counts = pd.pivot_table(
            df,
            index="买入周线趋势状态",
            columns="买入周线ADX分箱",
            values="指数代码",
            aggfunc="count",
            fill_value=0,
            observed=True,
        ).reset_index()

        pivot_avg_ret = pd.pivot_table(
            df,
            index="买入周线趋势状态",
            columns="买入周线ADX分箱",
            values="收益率(%)",
            aggfunc="mean",
            observed=True,
        ).reset_index()

        pivot_avg_max = pd.pivot_table(
            df,
            index="买入周线趋势状态",
            columns="买入周线ADX分箱",
            values="最大收益率(%)",
            aggfunc="mean",
            observed=True,
        ).reset_index()

        if "盈利" in df.columns:
            pivot_win_rate = pd.pivot_table(
                df,
                index="买入周线趋势状态",
                columns="买入周线ADX分箱",
                values="盈利",
                aggfunc="mean",
                observed=True,
            ).reset_index()
            # 转为百分比显示
            for col in pivot_win_rate.columns:
                if col == "买入周线趋势状态":
                    continue
                pivot_win_rate[col] = pd.to_numeric(pivot_win_rate[col], errors="coerce") * 100

    year_stats = pd.DataFrame()
    if "buy_year" in df.columns:
        year_stats = (
            df.groupby("buy_year", dropna=False)
            .agg(
                trades=("指数代码", "size"),
                indices=("指数代码", "nunique"),
                avg_max_return=("最大收益率(%)", "mean"),
                med_max_return=("最大收益率(%)", "median"),
                avg_return=("收益率(%)", "mean"),
                med_return=("收益率(%)", "median"),
                avg_weekly_adx=("买入周线ADX", "mean"),
                med_weekly_adx=("买入周线ADX", "median"),
                share_state1=("买入周线趋势状态", lambda s: (s == 1).mean()),
            )
            .reset_index()
            .sort_values("buy_year")
        )
        year_stats["share_state1(%)"] = year_stats["share_state1"] * 100
        year_stats = year_stats.drop(columns=["share_state1"])

    # 实际收益率分箱统计与周线趋势状态分布（仅统计 >=5% 的交易）
    return_bin_stats = pd.DataFrame()
    pivot_retbin_state_counts = pd.DataFrame()
    pivot_retbin_state_pct = pd.DataFrame()
    if "收益率分箱" in df.columns:
        return_bin_stats = (
            df.groupby("收益率分箱", observed=True)
            .agg(
                trades=("指数代码", "size"),
                indices=("指数代码", "nunique"),
                avg_return=("收益率(%)", "mean"),
                med_return=("收益率(%)", "median"),
                avg_weekly_adx=("买入周线ADX", "mean"),
                med_weekly_adx=("买入周线ADX", "median"),
            )
            .reset_index()
        )
        extra = _group_win_loss_stats(df, "收益率分箱")
        if not extra.empty:
            return_bin_stats = return_bin_stats.merge(extra, on="收益率分箱", how="left")

        if "买入周线趋势状态" in df.columns and "收益率(%)" in df.columns:
            df_ge5 = df[df["收益率(%)"] >= 5].copy()
            if not df_ge5.empty:
                pivot_counts_tmp = pd.pivot_table(
                    df_ge5,
                    index="收益率分箱",
                    columns="买入周线趋势状态",
                    values="指数代码",
                    aggfunc="count",
                    fill_value=0,
                    observed=True,
                )
                pivot_retbin_state_counts = pivot_counts_tmp.reset_index()

                pivot_pct_tmp = pivot_counts_tmp.div(pivot_counts_tmp.sum(axis=1), axis=0) * 100
                pivot_retbin_state_pct = pivot_pct_tmp.reset_index()

    # 趋势状态=0 时 ADX 的分布
    state0_adx_dist = pd.DataFrame()
    if "买入周线趋势状态" in df.columns and "买入周线ADX分箱" in df.columns:
        sub0 = df[df["买入周线趋势状态"] == 0].copy()
        if not sub0.empty:
            state0_adx_dist = (
                sub0.groupby("买入周线ADX分箱", observed=True)
                .agg(
                    trades=("指数代码", "size"),
                    indices=("指数代码", "nunique"),
                    avg_return=("收益率(%)", "mean"),
                    med_return=("收益率(%)", "median"),
                    avg_max_return=("最大收益率(%)", "mean"),
                    med_max_return=("最大收益率(%)", "median"),
                )
                .reset_index()
            )
            state0_adx_dist["share_state0(%)"] = state0_adx_dist["trades"] / float(len(sub0)) * 100
            extra = _group_win_loss_stats(sub0, "买入周线ADX分箱")
            if not extra.empty:
                state0_adx_dist = state0_adx_dist.merge(extra, on="买入周线ADX分箱", how="left")

    # ADX 逐1 分段（15-30）
    adx_1pt_15_30 = _adx_1pt_report(df, adx_col="买入周线ADX", start=15, end=30)

    # 月度/季度交易数
    monthly_counts = pd.DataFrame()
    quarterly_counts = pd.DataFrame()
    if "买入日期" in df.columns:
        tmp = df.copy()
        tmp["buy_month"] = pd.to_datetime(tmp["买入日期"], errors="coerce").dt.to_period("M").astype(str)
        tmp["buy_quarter"] = pd.to_datetime(tmp["买入日期"], errors="coerce").dt.to_period("Q").astype(str)

        monthly_counts = (
            tmp.groupby("buy_month", dropna=False)
            .agg(
                trades=("指数代码", "size"),
                indices=("指数代码", "nunique"),
                win_rate=("盈利", "mean"),
                avg_return=("收益率(%)", "mean"),
            )
            .reset_index()
            .sort_values("buy_month")
        )
        monthly_counts["win_rate(%)"] = monthly_counts["win_rate"] * 100
        monthly_counts = monthly_counts.drop(columns=["win_rate"])

        quarterly_counts = (
            tmp.groupby("buy_quarter", dropna=False)
            .agg(
                trades=("指数代码", "size"),
                indices=("指数代码", "nunique"),
                win_rate=("盈利", "mean"),
                avg_return=("收益率(%)", "mean"),
            )
            .reset_index()
            .sort_values("buy_quarter")
        )
        quarterly_counts["win_rate(%)"] = quarterly_counts["win_rate"] * 100
        quarterly_counts = quarterly_counts.drop(columns=["win_rate"])

    # Top10：按实际收益率排序
    top10_return = pd.DataFrame()
    if "收益率(%)" in df.columns:
        top10_return = df.sort_values("收益率(%)", ascending=False).head(10).copy()

    # 实际收益率 >= 20% 的交易清单（便于直接筛选导出）
    return_ge20 = pd.DataFrame()
    if "收益率(%)" in df.columns:
        return_ge20 = df[df["收益率(%)"] >= 20].sort_values("收益率(%)", ascending=False).copy()

    # 最大收益率 >= 20% 的交易清单（对齐你最初“最大收益>20%”的导出需求）
    max_return_ge20 = pd.DataFrame()
    if "最大收益率(%)" in df.columns:
        max_return_ge20 = df[df["最大收益率(%)"] >= 20].sort_values("最大收益率(%)", ascending=False).copy()

    # 预设过滤情景对比
    scenarios: list[tuple[str, str, Callable[[pd.DataFrame], pd.Series]]] = []

    def _all(d: pd.DataFrame) -> pd.Series:
        return pd.Series(True, index=d.index)

    scenarios.append(("baseline_all", "所有交易（不做周线过滤）", _all))

    if "买入周线趋势状态" in df.columns:
        scenarios.append(("weekly_state_1", "买入周线趋势状态 == 1", lambda d: d["买入周线趋势状态"] == 1))
        scenarios.append(("weekly_state_0", "买入周线趋势状态 == 0", lambda d: d["买入周线趋势状态"] == 0))
        scenarios.append(("weekly_state_nonneg", "买入周线趋势状态 ∈ {0,1,2}", lambda d: d["买入周线趋势状态"].isin([0, 1, 2])))

    if "买入周线ADX" in df.columns:
        scenarios.append(("weekly_adx_15_20", "买入周线ADX ∈ [15,20]", lambda d: d["买入周线ADX"].between(15, 20, inclusive="both")))
        scenarios.append(("weekly_adx_20_25", "买入周线ADX ∈ [20,25]", lambda d: d["买入周线ADX"].between(20, 25, inclusive="both")))
        scenarios.append(("weekly_adx_15_25", "买入周线ADX ∈ [15,25]", lambda d: d["买入周线ADX"].between(15, 25, inclusive="both")))
        scenarios.append(("weekly_adx_15_30", "买入周线ADX ∈ [15,30]", lambda d: d["买入周线ADX"].between(15, 30, inclusive="both")))
        scenarios.append(("weekly_adx_20_30", "买入周线ADX ∈ [20,30]", lambda d: d["买入周线ADX"].between(20, 30, inclusive="both")))

    if "买入周线趋势状态" in df.columns and "买入周线ADX" in df.columns:
        scenarios.append(
            (
                "state1_and_adx_20_30",
                "买入周线趋势状态==1 且 买入周线ADX ∈ [20,30]",
                lambda d: (d["买入周线趋势状态"] == 1) & d["买入周线ADX"].between(20, 30, inclusive="both"),
            )
        )
        scenarios.append(
            (
                "state1_and_adx_25_30",
                "买入周线趋势状态==1 且 买入周线ADX ∈ [25,30]",
                lambda d: (d["买入周线趋势状态"] == 1) & d["买入周线ADX"].between(25, 30, inclusive="both"),
            )
        )
        scenarios.append(
            (
                "state0_and_adx_15_20",
                "买入周线趋势状态==0 且 买入周线ADX ∈ [15,20]",
                lambda d: (d["买入周线趋势状态"] == 0) & d["买入周线ADX"].between(15, 20, inclusive="both"),
            )
        )

    if "买入周线下行趋势" in df.columns and "买入周线ADX_CHANGE" in df.columns:
        scenarios.append(
            (
                "weekly_down_and_adx_up_only",
                "买入周线下行趋势==1 且 买入周线ADX_CHANGE==1",
                lambda d: (d["买入周线下行趋势"] == 1) & (d["买入周线ADX_CHANGE"] == 1),
            )
        )
        scenarios.append(
            (
                "exclude_weekly_down_and_adx_up",
                "排除(买入周线下行趋势==1 且 买入周线ADX_CHANGE==1)",
                lambda d: ~(((d["买入周线下行趋势"] == 1) & (d["买入周线ADX_CHANGE"] == 1)).fillna(False)),
            )
        )

    scenario_rows: list[dict] = []
    for name, desc, mask_fn in scenarios:
        mask = mask_fn(df)
        scenario_rows.append(_scenario_metrics(df[mask].copy(), name, desc))
    scenario_df = pd.DataFrame(scenario_rows)

    # 写入Excel
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="trades", index=False)
        overall.to_excel(writer, sheet_name="overall", index=False)
        if not trend_stats.empty:
            trend_stats.to_excel(writer, sheet_name="stats_trend_state", index=False)
        if not adx_stats.empty:
            adx_stats.to_excel(writer, sheet_name="stats_weekly_adx_bins", index=False)
        if not adx_1pt_15_30.empty:
            adx_1pt_15_30.to_excel(writer, sheet_name="adx_1pt_15_30", index=False)
        if not pivot_counts.empty:
            pivot_counts.to_excel(writer, sheet_name="pivot_counts", index=False)
        if not pivot_avg_max.empty:
            pivot_avg_max.to_excel(writer, sheet_name="pivot_avg_max", index=False)
        if not pivot_avg_ret.empty:
            pivot_avg_ret.to_excel(writer, sheet_name="pivot_avg_ret", index=False)
        if not pivot_win_rate.empty:
            pivot_win_rate.to_excel(writer, sheet_name="pivot_win_rate_pct", index=False)
        if not year_stats.empty:
            year_stats.to_excel(writer, sheet_name="stats_buy_year", index=False)
        if not return_bin_stats.empty:
            return_bin_stats.to_excel(writer, sheet_name="stats_return_bins", index=False)
        if not pivot_retbin_state_counts.empty:
            pivot_retbin_state_counts.to_excel(writer, sheet_name="pivot_retbin_state_cnt", index=False)
        if not pivot_retbin_state_pct.empty:
            pivot_retbin_state_pct.to_excel(writer, sheet_name="pivot_retbin_state_pct", index=False)
        if not state0_adx_dist.empty:
            state0_adx_dist.to_excel(writer, sheet_name="state0_adx_dist", index=False)
        if not monthly_counts.empty:
            monthly_counts.to_excel(writer, sheet_name="monthly_trade_counts", index=False)
        if not quarterly_counts.empty:
            quarterly_counts.to_excel(writer, sheet_name="quarterly_trade_counts", index=False)
        if not top10_return.empty:
            top10_return.to_excel(writer, sheet_name="top10_return", index=False)
        if not return_ge20.empty:
            return_ge20.to_excel(writer, sheet_name="return_ge20", index=False)
        if not max_return_ge20.empty:
            max_return_ge20.to_excel(writer, sheet_name="max_ret_ge20", index=False)
        scenario_df.to_excel(writer, sheet_name="filter_scenarios", index=False)

    print(f"已写入报告: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
