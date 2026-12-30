#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
计算「汇智乾坤」持仓基金的技术指标（同指数策略口径）：
- 数据源：`汇智乾坤/fund_nav_em/*.csv`（由 hzqk_fund_nav_em_pipeline.py 生成）
- 价格口径：用净值作为收盘价；开盘/最高/最低用收盘价替代（伪 OHLC）
- 输出：日线、周线的 ADX 与 BASICTREND（含 BASICTREND_SHORT）

用法：
  python3 update_hzqk_fund_indicators.py
  python3 update_hzqk_fund_indicators.py --codes 000218,501305
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from 总量策略.utils.technical_indicators import TechnicalIndicators


NAV_COL_PRIORITY = ["累计净值", "单位净值", "模拟复权净值"]


@dataclass(frozen=True)
class FundMeta:
    code: str
    name: str
    fund_type: str | None = None


def _normalize_code(value: str) -> str:
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    if s.isdigit():
        return s.zfill(6)
    return s


def _pick_nav_col(df: pd.DataFrame) -> str:
    for col in NAV_COL_PRIORITY:
        if col in df.columns and df[col].notna().any():
            return col
    raise ValueError(f"找不到可用的净值列，期望存在其一: {NAV_COL_PRIORITY}")


def _load_manifest(nav_dir: Path) -> list[FundMeta]:
    manifest = nav_dir / "manifest.csv"
    if manifest.exists():
        mdf = pd.read_csv(manifest, dtype={"基金代码": str})
        metas = []
        for _, row in mdf.iterrows():
            code = _normalize_code(row.get("基金代码", ""))
            name = str(row.get("基金名称", "")).strip()
            if code:
                metas.append(FundMeta(code=code, name=name))
        return metas

    metas = []
    for p in sorted(nav_dir.glob("*.csv")):
        if p.name.lower() == "manifest.csv":
            continue
        code = p.stem
        if code.isdigit() and len(code) <= 6:
            metas.append(FundMeta(code=code.zfill(6), name=""))
    return metas


def _load_nav_series(path: Path, *, meta: FundMeta | None = None) -> tuple[pd.DataFrame, str]:
    df = pd.read_csv(path, dtype={"基金代码": str})
    date_col = "净值日期" if "净值日期" in df.columns else ("date" if "date" in df.columns else None)
    if date_col is None:
        raise ValueError(f"找不到日期列（净值日期/date）: {path}")

    nav_col = _pick_nav_col(df)
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[nav_col] = pd.to_numeric(df[nav_col], errors="coerce")

    # 统一基金信息
    if "基金代码" not in df.columns:
        df["基金代码"] = meta.code if meta else path.stem
    df["基金代码"] = df["基金代码"].map(_normalize_code)

    if "基金名称" not in df.columns:
        df["基金名称"] = meta.name if meta else ""

    if "基金类型" not in df.columns:
        df["基金类型"] = meta.fund_type if meta else ""

    keep_cols = ["基金代码", "基金名称", "基金类型", date_col, nav_col]
    df = df[keep_cols]
    df = df.dropna(subset=[date_col, nav_col]).sort_values(date_col)
    df = df.drop_duplicates(subset=[date_col], keep="last")
    df = df.rename(columns={date_col: "date", nav_col: "close"})
    df["open"] = df["close"]
    df["high"] = df["close"]
    df["low"] = df["close"]
    df = df[["基金代码", "基金名称", "基金类型", "date", "open", "high", "low", "close"]].copy()
    return df, nav_col


def _to_weekly_ohlc(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    对日线伪OHLC做周线聚合：open=first, high=max, low=min, close=last（W-FRI）。
    参考 `指数策略/index_data_processor.py`，并避免周线最后一根K线日期落在未来。
    """
    if daily_df.empty:
        return daily_df

    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    df = df.set_index("date")

    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    weekly = df.resample("W-FRI").agg(agg).dropna()
    weekly.index.name = "date"

    if weekly.empty:
        return weekly.reset_index()

    # 修正最后一根周线的日期标签（避免是未来周五）
    today = pd.Timestamp.now().normalize()
    current_weekday = today.weekday()
    current_week_monday = today - pd.Timedelta(days=current_weekday)
    current_week_friday = current_week_monday + pd.Timedelta(days=4)
    last_weekly_date = weekly.index[-1]
    last_daily_date = df.index[-1]

    is_current_week = current_week_monday <= last_weekly_date <= current_week_friday
    has_current_week_data = current_week_monday <= last_daily_date <= today
    if is_current_week and has_current_week_data:
        target_date = min(last_daily_date.normalize(), current_week_friday)
        new_index = list(weekly.index[:-1]) + [target_date]
        weekly.index = pd.DatetimeIndex(new_index, name="date")

    weekly = weekly.reset_index()
    return weekly


def _calc_adx_basictrend(ohlc: pd.DataFrame) -> pd.DataFrame:
    if ohlc.empty:
        return ohlc

    calc_df = ohlc.copy()
    calc_df["date"] = pd.to_datetime(calc_df["date"], errors="coerce")
    calc_df = calc_df.dropna(subset=["date"]).sort_values("date").set_index("date")

    base = calc_df[["open", "high", "low", "close"]].copy()
    base = base.rename(columns={"open": "开盘", "high": "最高", "low": "最低", "close": "收盘"})

    # 只计算本任务需要的指标（同指数策略口径）
    base = TechnicalIndicators.calculate_ma(base, periods=[30, 60, 200])
    base = TechnicalIndicators.calculate_adx(base, n=14)
    base = TechnicalIndicators.calculate_basictrend(base)
    base = TechnicalIndicators.calculate_basictrend_short(base)

    out = calc_df[["open", "high", "low", "close"]].copy()
    out["ADX"] = pd.to_numeric(base.get("ADX"), errors="coerce")
    out["BASICTREND"] = pd.to_numeric(base.get("BASICTREND"), errors="coerce").fillna(0).astype(int)
    out["BASICTREND_SHORT"] = pd.to_numeric(base.get("BASICTREND_SHORT"), errors="coerce").fillna(0).astype(int)
    out = out.reset_index().rename(columns={"date": "date"})
    return out


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="计算汇智乾坤基金的日线/周线 ADX + BASICTREND")
    p.add_argument("--nav-dir", type=Path, default=Path("汇智乾坤/fund_nav_em"))
    p.add_argument("--out-dir", type=Path, default=Path("汇智乾坤/fund_indicators"))
    p.add_argument("--codes", type=str, default="", help="只处理指定基金代码（逗号分隔）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    nav_dir: Path = args.nav_dir
    out_dir: Path = args.out_dir
    daily_dir = out_dir / "daily"
    weekly_dir = out_dir / "weekly"
    daily_dir.mkdir(parents=True, exist_ok=True)
    weekly_dir.mkdir(parents=True, exist_ok=True)

    metas = _load_manifest(nav_dir)
    codes_filter = {_normalize_code(x) for x in args.codes.split(",") if str(x).strip()} if args.codes else None
    if codes_filter:
        metas = [m for m in metas if m.code in codes_filter]

    if not metas:
        raise RuntimeError(f"未找到可处理的基金（nav_dir={nav_dir}）")

    summary_rows = []
    for idx, meta in enumerate(metas, start=1):
        path = nav_dir / f"{meta.code}.csv"
        if not path.exists():
            print(f"[{idx}/{len(metas)}] 跳过 {meta.code}（缺少文件: {path}）")
            continue

        print(f"[{idx}/{len(metas)}] 处理 {meta.code} {meta.name} ...")
        daily_ohlc, nav_col = _load_nav_series(path, meta=meta)
        daily_ind = _calc_adx_basictrend(daily_ohlc)
        daily_ind.insert(0, "基金代码", meta.code)
        daily_ind.insert(1, "基金名称", meta.name)
        daily_ind.insert(2, "净值列", nav_col)
        daily_ind.to_csv(daily_dir / f"{meta.code}_daily.csv", index=False, encoding="utf-8-sig")

        weekly_ohlc = _to_weekly_ohlc(daily_ohlc)
        weekly_ind = _calc_adx_basictrend(weekly_ohlc)
        weekly_ind.insert(0, "基金代码", meta.code)
        weekly_ind.insert(1, "基金名称", meta.name)
        weekly_ind.insert(2, "净值列", nav_col)
        weekly_ind.to_csv(weekly_dir / f"{meta.code}_weekly.csv", index=False, encoding="utf-8-sig")

        # 汇总最新一行
        last_daily = daily_ind.tail(1).to_dict(orient="records")[0] if not daily_ind.empty else {}
        last_weekly = weekly_ind.tail(1).to_dict(orient="records")[0] if not weekly_ind.empty else {}
        summary_rows.append(
            {
                "基金代码": meta.code,
                "基金名称": meta.name,
                "净值列": nav_col,
                "日线日期": last_daily.get("date"),
                "日线收盘": last_daily.get("close"),
                "日线ADX": last_daily.get("ADX"),
                "日线BASICTREND": last_daily.get("BASICTREND"),
                "日线BASICTREND_SHORT": last_daily.get("BASICTREND_SHORT"),
                "周线日期": last_weekly.get("date"),
                "周线收盘": last_weekly.get("close"),
                "周线ADX": last_weekly.get("ADX"),
                "周线BASICTREND": last_weekly.get("BASICTREND"),
                "周线BASICTREND_SHORT": last_weekly.get("BASICTREND_SHORT"),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(["日线ADX"], ascending=False)
        summary_df.to_csv(out_dir / "fund_adx_basictrend_latest.csv", index=False, encoding="utf-8-sig")
        with pd.ExcelWriter(out_dir / "fund_adx_basictrend_latest.xlsx", engine="openpyxl") as writer:
            summary_df.to_excel(writer, index=False, sheet_name="latest")

    print(f"日线输出: {daily_dir}")
    print(f"周线输出: {weekly_dir}")
    print(f"汇总输出: {out_dir / 'fund_adx_basictrend_latest.xlsx'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
