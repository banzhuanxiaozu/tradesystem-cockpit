"""
在不显著牺牲年化收益(CAGR)的前提下，减少交易次数（15个精选指数）。

口径（与此前分析一致）：
- 15个指数等权“独立资金池”，每个指数内部按交易顺序复利；
- 收益在卖出日一次性结算（不做持仓期间的逐日盯市），用于对比过滤规则对CAGR/回撤/频次的影响。

数据来源：
- 默认读取 `交易明细_20260103_211114.xlsx`（或用 --input 指定）

输出：
- 终端打印各方案对比
- 可选保存Excel报告（--output）
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import numpy as np
import pandas as pd


SELECTED_INDICES = [
    "980017",
    "931494",
    "930986",
    "H30182",
    "930652",
    "399673",
    "930713",
    "931079",
    "930997",
    "000941",
    "930708",
    "930598",
    "930726",
    "H30270",
    "932000",
]


REQUIRED_COLS = [
    "指数代码",
    "买入日期",
    "卖出日期",
    "最终收益率(%)",
    "买入日_ADX",
    "买入日_high",
    "买入日_low",
    "买入日_成交额比值",
    "买入日_CROWDING",
    "买入日_BASICTREND",
]


@dataclass(frozen=True)
class Perf:
    trades: int
    trades_per_year_mean: float
    trades_per_year_median: float
    active_years: int
    years: int
    total_return: float
    cagr: float
    max_drawdown: float
    hold_days_median: float
    hold_days_p75: float


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def load_trades(input_path: str, indices: Iterable[str]) -> pd.DataFrame:
    xls = pd.ExcelFile(input_path)

    # 优先选择“交易明细_周线”（来自周线筛选分析输出），否则自动扫描包含所需列的sheet
    sheet_name = "交易明细_周线" if "交易明细_周线" in xls.sheet_names else None
    if sheet_name is None:
        for candidate in xls.sheet_names:
            header = pd.read_excel(xls, sheet_name=candidate, nrows=0)
            if all(c in header.columns for c in REQUIRED_COLS):
                sheet_name = candidate
                break

    if sheet_name is None:
        # 兜底：用第一个sheet报错提示缺列
        header = pd.read_excel(xls, sheet_name=xls.sheet_names[0], nrows=0)
        missing = [c for c in REQUIRED_COLS if c not in header.columns]
        raise ValueError(f"输入文件缺少必要列: {missing}（且未找到包含全部所需列的sheet）")

    df = pd.read_excel(xls, sheet_name=sheet_name, usecols=REQUIRED_COLS)
    df = df.dropna(
        subset=[
            "买入日期",
            "卖出日期",
            "最终收益率(%)",
            "买入日_ADX",
            "买入日_high",
            "买入日_low",
            "买入日_成交额比值",
            "买入日_CROWDING",
            "买入日_BASICTREND",
        ]
    )

    df["指数代码"] = df["指数代码"].astype(str)
    df = df[df["指数代码"].isin(set(indices))].copy()

    df["买入日期"] = pd.to_datetime(df["买入日期"])
    df["卖出日期"] = pd.to_datetime(df["卖出日期"])
    df["ret"] = pd.to_numeric(df["最终收益率(%)"], errors="coerce").astype(float) / 100.0

    for col in ["买入日_ADX", "买入日_成交额比值", "买入日_CROWDING", "买入日_BASICTREND"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["hold_days"] = (df["卖出日期"] - df["买入日期"]).dt.days
    return df


def build_equity(trades: pd.DataFrame, indices: list[str]) -> pd.Series:
    start_date = trades["买入日期"].min()
    end_date = trades["卖出日期"].max()

    equity_by_code = {code: 1.0 for code in indices}

    events = trades[["卖出日期", "指数代码", "ret"]].copy()
    events["factor"] = 1.0 + events["ret"]
    events = events.sort_values("卖出日期")

    records: list[tuple[pd.Timestamp, float]] = [(start_date, float(sum(equity_by_code.values())))]
    for date, group in events.groupby("卖出日期", sort=True):
        for _, row in group.iterrows():
            equity_by_code[str(row["指数代码"])] *= float(row["factor"])
        records.append((pd.to_datetime(date), float(sum(equity_by_code.values()))))

    equity = pd.Series([v for _, v in records], index=pd.to_datetime([d for d, _ in records]), name="equity").sort_index()
    if equity.index[-1] < end_date:
        equity.loc[end_date] = equity.iloc[-1]
        equity = equity.sort_index()
    return equity


def calc_perf(trades: pd.DataFrame, indices: list[str]) -> Perf:
    equity = build_equity(trades, indices)
    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0

    days = (equity.index[-1] - equity.index[0]).days
    cagr = (1.0 + total_return) ** (365.25 / days) - 1.0 if days > 0 else np.nan

    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    max_drawdown = float(drawdown.min())

    buy_year = trades["买入日期"].dt.year
    year_counts = trades.groupby(buy_year).size()
    years = list(range(int(buy_year.min()), int(buy_year.max()) + 1))
    year_counts = year_counts.reindex(years, fill_value=0)

    return Perf(
        trades=int(len(trades)),
        trades_per_year_mean=float(year_counts.mean()),
        trades_per_year_median=float(year_counts.median()),
        active_years=int((year_counts > 0).sum()),
        years=int(len(year_counts)),
        total_return=float(total_return),
        cagr=float(cagr),
        max_drawdown=max_drawdown,
        hold_days_median=float(trades["hold_days"].median()),
        hold_days_p75=float(trades["hold_days"].quantile(0.75)),
    )


def scenario_masks(df: pd.DataFrame, amount_ratio_thr: float, crowding_thr: float | None) -> dict[str, pd.Series]:
    mask_all = pd.Series(True, index=df.index)

    # 经验上“容易吃回撤/假突破”的ADX区间：40-46
    mask_adx_ok = ~((df["买入日_ADX"] >= 40) & (df["买入日_ADX"] < 46))

    # 成交额比值：当日成交额 / 近5日均值（<1 表示低于均值）
    mask_amt = df["买入日_成交额比值"] >= amount_ratio_thr

    # 稳健版本：强趋势(BASICTREND==1)允许放宽成交额过滤，避免牛市漏掉“无量慢牛”的赢家
    mask_amt_cond = (df["买入日_BASICTREND"] == 1) | mask_amt

    masks = {
        "baseline": mask_all,
        "A_excl_ADX40-46": mask_adx_ok,
        f"B_excl_ADX40-46__amt>={amount_ratio_thr:.2f}": mask_adx_ok & mask_amt,
        f"C_excl_ADX40-46__strong_trend_or_amt>={amount_ratio_thr:.2f}": mask_adx_ok & mask_amt_cond,
    }

    if crowding_thr is not None:
        mask_crowd = ~(df["买入日_CROWDING"] > crowding_thr)
        masks[f"D_excl_ADX40-46__amt>={amount_ratio_thr:.2f}__crowd<={crowding_thr:.3f}"] = mask_adx_ok & mask_amt & mask_crowd

    return masks


def to_report_row(name: str, base: Perf, perf: Perf) -> dict:
    return {
        "方案": name,
        "交易数": perf.trades,
        "保留比例": perf.trades / base.trades if base.trades else np.nan,
        "年均交易": perf.trades_per_year_mean,
        "年化CAGR": perf.cagr,
        "CAGR差": perf.cagr - base.cagr,
        "最大回撤": perf.max_drawdown,
        "回撤改善": perf.max_drawdown - base.max_drawdown,
        "总收益": perf.total_return,
        "持仓中位数(日)": perf.hold_days_median,
        "持仓P75(日)": perf.hold_days_p75,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="交易明细_20260103_211114.xlsx", help="交易明细Excel路径")
    parser.add_argument("--output", default="", help="输出Excel路径（可选）")
    parser.add_argument("--amount-ratio-thr", type=float, default=0.95, help="成交额比值阈值（默认0.95）")
    parser.add_argument("--crowding-thr", type=float, default=float("nan"), help="拥挤度上限（可选，例如0.992/0.984）")
    args = parser.parse_args()

    df = load_trades(args.input, SELECTED_INDICES)
    if df.empty:
        raise RuntimeError("过滤后无交易记录（请检查输入文件与指数列表）")

    indices = list(SELECTED_INDICES)
    base_perf = calc_perf(df, indices)

    crowd_thr = None if np.isnan(args.crowding_thr) else float(args.crowding_thr)
    masks = scenario_masks(df, amount_ratio_thr=float(args.amount_ratio_thr), crowding_thr=crowd_thr)

    rows = []
    perfs: dict[str, Perf] = {}
    for name, mask in masks.items():
        perf = calc_perf(df[mask].copy(), indices)
        perfs[name] = perf
        rows.append(to_report_row(name, base_perf, perf))

    report = pd.DataFrame(rows).sort_values(["年化CAGR", "交易数"], ascending=[False, True]).reset_index(drop=True)

    print("=== 15个精选指数：减少交易次数 vs 年化收益（口径：指数独立资金池） ===")
    print(f"输入: {args.input}")
    print(f"交易区间: {df['买入日期'].min().date()} -> {df['卖出日期'].max().date()}")
    print(f"基准交易数: {base_perf.trades}，年均{base_perf.trades_per_year_mean:.1f}笔，CAGR={_fmt_pct(base_perf.cagr)}，最大回撤={_fmt_pct(base_perf.max_drawdown)}")
    print()

    display = report[
        [
            "方案",
            "交易数",
            "保留比例",
            "年均交易",
            "年化CAGR",
            "CAGR差",
            "最大回撤",
            "回撤改善",
        ]
    ].copy()
    display["保留比例"] = display["保留比例"].map(lambda x: f"{x*100:.1f}%")
    display["年化CAGR"] = display["年化CAGR"].map(_fmt_pct)
    display["CAGR差"] = display["CAGR差"].map(_fmt_pct)
    display["最大回撤"] = display["最大回撤"].map(_fmt_pct)
    display["回撤改善"] = display["回撤改善"].map(_fmt_pct)
    display["年均交易"] = display["年均交易"].map(lambda x: f"{x:.1f}")

    print(display.to_string(index=False))

    if args.output:
        output_path = args.output
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"交易频次优化报告_{ts}.xlsx"

    if output_path:
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            report.to_excel(writer, sheet_name="summary", index=False)

            # 年度交易次数分布
            df_year = df.copy()
            df_year["year"] = df_year["买入日期"].dt.year
            years = list(range(int(df_year["year"].min()), int(df_year["year"].max()) + 1))
            yearly_rows = []
            for name, mask in masks.items():
                counts = df_year[mask].groupby("year").size().reindex(years, fill_value=0)
                yearly_rows.append(pd.DataFrame({"year": years, "trades": counts.values, "scenario": name}))
            yearly = pd.concat(yearly_rows, ignore_index=True)
            yearly.to_excel(writer, sheet_name="yearly_trades", index=False)

        print(f"\n已保存: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
