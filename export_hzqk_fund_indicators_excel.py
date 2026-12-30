#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把“ADX阈值筛选出来的基金”的日线/周线指标打包成一个 Excel，方便直接打开查看。

默认规则：
- 周线 ADX > 40 或 日线 ADX > 40 的基金都会被纳入

输入（由 update_hzqk_fund_indicators.py 生成）：
- 汇总：汇智乾坤/fund_indicators/fund_adx_basictrend_latest.csv
- 明细：汇智乾坤/fund_indicators/daily/*_daily.csv、weekly/*_weekly.csv

输出：
- 汇智乾坤/fund_indicators/fund_indicators_adx_gt40.xlsx
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd


def _normalize_code(value: str) -> str:
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    if s.isdigit():
        return s.zfill(6)
    return s


def _load_returns_from_ohlc_csv(path: Path, *, code: str) -> pd.Series:
    df = pd.read_csv(path)
    if "date" not in df.columns or "close" not in df.columns:
        raise ValueError(f"缺少必要列(date/close): {path}")
    s = df[["date", "close"]].copy()
    s["date"] = pd.to_datetime(s["date"], errors="coerce")
    s["close"] = pd.to_numeric(s["close"], errors="coerce")
    s = s.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    series = s.set_index("date")["close"].pct_change()
    series.name = code
    return series


def _build_corr_and_nobs(
    series_list: list[pd.Series],
    *,
    window_days: int,
    min_periods: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not series_list:
        return pd.DataFrame(), pd.DataFrame()

    end_dates = [s.dropna().index.max() for s in series_list if len(s.dropna())]
    if not end_dates:
        return pd.DataFrame(), pd.DataFrame()

    end_date = max(end_dates)
    start_date = end_date - pd.Timedelta(days=int(window_days))
    filtered = [s.loc[s.index >= start_date] for s in series_list]
    returns_wide = pd.concat(filtered, axis=1)

    corr = returns_wide.corr(min_periods=int(min_periods))
    mask = returns_wide.notna().astype(int)
    nobs = mask.T.dot(mask)
    return corr, nobs


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="导出 ADX>阈值 的基金指标 Excel")
    p.add_argument(
        "--ind-dir",
        type=Path,
        default=Path("汇智乾坤/fund_indicators"),
        help="update_hzqk_fund_indicators.py 的输出目录",
    )
    p.add_argument("--weekly-adx-gt", type=float, default=40.0)
    p.add_argument("--daily-adx-gt", type=float, default=40.0)
    p.add_argument("--corr-window-days", type=int, default=365 * 3, help="相关性窗口（自然日）")
    p.add_argument("--corr-min-days-daily", type=int, default=120, help="日收益相关性最少重叠天数")
    p.add_argument("--corr-min-days-weekly", type=int, default=26, help="周收益相关性最少重叠周数")
    p.add_argument(
        "--out-xlsx",
        type=Path,
        default=Path("汇智乾坤/fund_indicators/fund_indicators_adx_gt40.xlsx"),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    ind_dir: Path = args.ind_dir
    latest_csv = ind_dir / "fund_adx_basictrend_latest.csv"
    if not latest_csv.exists():
        raise FileNotFoundError(f"找不到汇总文件: {latest_csv}")

    latest = pd.read_csv(latest_csv, dtype={"基金代码": str})
    latest["基金代码"] = latest["基金代码"].map(_normalize_code)
    latest["日线ADX"] = pd.to_numeric(latest["日线ADX"], errors="coerce")
    latest["周线ADX"] = pd.to_numeric(latest["周线ADX"], errors="coerce")

    mask = (latest["周线ADX"] > float(args.weekly_adx_gt)) | (latest["日线ADX"] > float(args.daily_adx_gt))
    picked = latest.loc[mask].copy()
    picked = picked.sort_values(["周线ADX", "日线ADX"], ascending=False)
    codes = picked["基金代码"].tolist()

    out_xlsx: Path = args.out_xlsx
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)

    meta_df = pd.DataFrame(
        [
            {"key": "generated_at", "value": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
            {"key": "weekly_adx_gt", "value": args.weekly_adx_gt},
            {"key": "daily_adx_gt", "value": args.daily_adx_gt},
            {"key": "picked_count", "value": len(codes)},
        ]
    )

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        meta_df.to_excel(writer, index=False, sheet_name="meta")
        picked.to_excel(writer, index=False, sheet_name="latest_filtered")
        latest.to_excel(writer, index=False, sheet_name="latest_all")

        daily_dir = ind_dir / "daily"
        weekly_dir = ind_dir / "weekly"
        daily_returns = []
        weekly_returns = []
        for code in codes:
            daily_path = daily_dir / f"{code}_daily.csv"
            weekly_path = weekly_dir / f"{code}_weekly.csv"
            if daily_path.exists():
                df = pd.read_csv(daily_path, dtype={"基金代码": str})
                sheet = f"{code}_D"
                df.to_excel(writer, index=False, sheet_name=sheet[:31])
                daily_returns.append(_load_returns_from_ohlc_csv(daily_path, code=code))
            if weekly_path.exists():
                df = pd.read_csv(weekly_path, dtype={"基金代码": str})
                sheet = f"{code}_W"
                df.to_excel(writer, index=False, sheet_name=sheet[:31])
                weekly_returns.append(_load_returns_from_ohlc_csv(weekly_path, code=code))

        # 相关性矩阵（收益率）
        corr_d, nobs_d = _build_corr_and_nobs(
            daily_returns,
            window_days=args.corr_window_days,
            min_periods=args.corr_min_days_daily,
        )
        if not corr_d.empty:
            corr_d.to_excel(writer, sheet_name="corr_daily")
            nobs_d.to_excel(writer, sheet_name="corr_daily_nobs")

        corr_w, nobs_w = _build_corr_and_nobs(
            weekly_returns,
            window_days=args.corr_window_days,
            min_periods=args.corr_min_days_weekly,
        )
        if not corr_w.empty:
            corr_w.to_excel(writer, sheet_name="corr_weekly")
            nobs_w.to_excel(writer, sheet_name="corr_weekly_nobs")

    print(f"已导出: {out_xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
