#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
为交易明细追加「买点对应的周线字段」并导出到 Excel。

匹配规则：对每笔交易的买入日期，取周线数据中 date <= 买入日期 的最近一条记录。
（与 WeeklyDataManager.align_daily_weekly_data 的 backward 对齐一致）

追加字段：
- 买入周线趋势状态（TREND_STATE）
- 买入周线ADX（ADX）
- 买入周线ADX_CHANGE（ADX_CHANGE）
- 买入周线下行趋势（BASICTREND_DOWN_SHORT，自定义：不要求MA200）
"""

from __future__ import annotations

import argparse
import os
from typing import Iterable, Optional

import pandas as pd

from weekly_data_manager import get_weekly_data_manager


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        help="输入交易明细 Excel 路径（例如 ./trend_segment_trades_gt20pct_2010_to_20251227.xlsx）",
    )
    parser.add_argument(
        "--output",
        default="",
        help="输出 Excel 路径（默认：在同目录追加 _with_weekly.xlsx）",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    in_path = os.path.abspath(args.input)
    if not os.path.exists(in_path):
        raise SystemExit(f"输入文件不存在: {in_path}")

    out_path = args.output.strip()
    if not out_path:
        base, ext = os.path.splitext(in_path)
        out_path = f"{base}_with_weekly.xlsx" if ext.lower() != ".xlsx" else f"{base}_with_weekly.xlsx"
    out_path = os.path.abspath(out_path)

    trades_df = pd.read_excel(in_path)
    required_cols = {"指数代码", "买入日期"}
    missing = required_cols - set(trades_df.columns)
    if missing:
        raise SystemExit(f"输入文件缺少列: {sorted(missing)}")

    trades_df["指数代码"] = trades_df["指数代码"].astype(str)
    trades_df["_buy_date"] = pd.to_datetime(trades_df["买入日期"], errors="coerce")
    trades_df["_row_id"] = range(len(trades_df))

    # 预置输出列
    trades_df["买入周线日期"] = pd.NaT
    trades_df["买入周线趋势状态"] = pd.NA
    trades_df["买入周线ADX"] = pd.NA
    trades_df["买入周线ADX_CHANGE"] = pd.NA
    trades_df["买入周线下行趋势"] = pd.NA

    base_dir = os.path.dirname(os.path.abspath(__file__))
    weekly_mgr = get_weekly_data_manager(base_dir)

    codes = trades_df["指数代码"].dropna().unique().tolist()
    total_codes = len(codes)

    for i, code in enumerate(codes, start=1):
        sub = trades_df.loc[trades_df["指数代码"] == code, ["_row_id", "_buy_date"]].copy()
        sub = sub.dropna(subset=["_buy_date"])
        if sub.empty:
            continue

        weekly_df = weekly_mgr.load_weekly_data(code, use_indicators=True)
        if weekly_df is None or weekly_df.empty or "date" not in weekly_df.columns:
            continue

        weekly_df = weekly_df.copy()
        weekly_df["date"] = pd.to_datetime(weekly_df["date"], errors="coerce")
        weekly_df = weekly_df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        if weekly_df.empty:
            continue

        # 必需列：TREND_STATE / ADX（其余列缺失时用 NA 补齐）
        if "TREND_STATE" not in weekly_df.columns or "ADX" not in weekly_df.columns:
            continue

        if "ADX_CHANGE" not in weekly_df.columns:
            weekly_df["ADX_CHANGE"] = pd.NA

        # 计算自定义「周线下行趋势」指标（不要求 MA200）
        # 条件（与 BASICTREND_SHORT 对称）：
        # 1) DMN > DMP
        # 2) ADX > DMP
        # 3) close < MA30
        # 4) MA60 向下（diff < 0）
        required_down_cols = {"DMP", "DMN", "ADX", "MA30", "MA60", "close"}
        if required_down_cols.issubset(set(weekly_df.columns)):
            dmp = pd.to_numeric(weekly_df["DMP"], errors="coerce")
            dmn = pd.to_numeric(weekly_df["DMN"], errors="coerce")
            adx = pd.to_numeric(weekly_df["ADX"], errors="coerce")
            close = pd.to_numeric(weekly_df["close"], errors="coerce")
            ma30 = pd.to_numeric(weekly_df["MA30"], errors="coerce")
            ma60 = pd.to_numeric(weekly_df["MA60"], errors="coerce")
            ma60_slope = ma60.diff()

            down = (dmn > dmp) & (adx > dmp) & (close < ma30) & (ma60_slope < 0)
            weekly_df["BASICTREND_DOWN_SHORT"] = down.fillna(False).astype(int)
        else:
            weekly_df["BASICTREND_DOWN_SHORT"] = pd.NA

        weekly_small = weekly_df[["date", "TREND_STATE", "ADX", "ADX_CHANGE", "BASICTREND_DOWN_SHORT"]].copy()
        sub_sorted = sub.sort_values("_buy_date")

        merged = pd.merge_asof(
            sub_sorted,
            weekly_small.sort_values("date"),
            left_on="_buy_date",
            right_on="date",
            direction="backward",
        )

        merged = merged.set_index("_row_id")
        trades_df.loc[trades_df["_row_id"].isin(merged.index), "买入周线日期"] = merged["date"]
        trades_df.loc[trades_df["_row_id"].isin(merged.index), "买入周线趋势状态"] = merged["TREND_STATE"]
        trades_df.loc[trades_df["_row_id"].isin(merged.index), "买入周线ADX"] = merged["ADX"]
        trades_df.loc[trades_df["_row_id"].isin(merged.index), "买入周线ADX_CHANGE"] = merged["ADX_CHANGE"]
        trades_df.loc[trades_df["_row_id"].isin(merged.index), "买入周线下行趋势"] = merged["BASICTREND_DOWN_SHORT"]

        if i % 20 == 0 or i == total_codes:
            print(f"[{i}/{total_codes}] 周线补全进度：{code}")

    # 清理临时列
    trades_df = trades_df.drop(columns=["_buy_date", "_row_id"], errors="ignore")

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        trades_df.to_excel(writer, sheet_name="trades", index=False)

    print(f"已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
