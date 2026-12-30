#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests


HOLDINGS_REQUIRED_COLS = {
    "基金代码",
    "基金名称",
    "持有份额",
    "平均成本",
    "最新净值",
    "净值日期",
    "持有市值",
    "持有收益率",
}


def normalize_fund_code(value) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if not s:
        return ""
    if s.endswith(".0"):
        s = s[:-2]
    s = s.replace(" ", "")
    if s.isdigit():
        return s.zfill(6)
    return s


def read_holdings_xlsx(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    missing = sorted(HOLDINGS_REQUIRED_COLS - set(df.columns))
    if missing:
        raise ValueError(f"持仓表缺少必要列: {missing}")
    df = df.copy()
    df["基金代码"] = df["基金代码"].map(normalize_fund_code)
    df["净值日期"] = pd.to_datetime(df["净值日期"], errors="coerce").dt.date
    df["持有市值"] = pd.to_numeric(df["持有市值"], errors="coerce")
    df["持有份额"] = pd.to_numeric(df["持有份额"], errors="coerce")
    df["平均成本"] = pd.to_numeric(df["平均成本"], errors="coerce")
    df["最新净值"] = pd.to_numeric(df["最新净值"], errors="coerce")
    df["持有收益率"] = pd.to_numeric(df["持有收益率"], errors="coerce")
    return df


def build_fund_manifest(holdings_df: pd.DataFrame) -> pd.DataFrame:
    df = holdings_df.copy()
    df = df.sort_values(["持有市值"], ascending=False)
    total_mv = float(df["持有市值"].sum())
    if total_mv > 0:
        df["权重"] = df["持有市值"] / total_mv
    else:
        df["权重"] = np.nan
    cols = [
        "基金代码",
        "基金名称",
        "权重",
        "持有市值",
        "持有份额",
        "平均成本",
        "最新净值",
        "净值日期",
        "持有收益率",
    ]
    return df[cols].reset_index(drop=True)


@dataclass(frozen=True)
class FetchResult:
    symbol: str
    fund_type: str  # open | money | unknown
    nav_df: pd.DataFrame


def _import_akshare():
    try:
        import akshare as ak  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("缺少依赖 akshare，请先安装 requirements.txt") from e
    return ak


def fetch_open_end_nav_history_em(symbol: str, *, period: str = "成立来") -> pd.DataFrame:
    ak = _import_akshare()
    unit_df = ak.fund_open_fund_info_em(symbol=symbol, indicator="单位净值走势", period=period)
    acc_df = ak.fund_open_fund_info_em(symbol=symbol, indicator="累计净值走势", period=period)

    if unit_df is None or len(unit_df) == 0:
        raise RuntimeError("open-end: empty 单位净值走势")

    unit_df = unit_df.copy()
    unit_df["净值日期"] = pd.to_datetime(unit_df["净值日期"], errors="coerce").dt.date
    unit_df["单位净值"] = pd.to_numeric(unit_df["单位净值"], errors="coerce")
    unit_df["日增长率"] = pd.to_numeric(unit_df["日增长率"], errors="coerce")

    if acc_df is not None and len(acc_df) > 0:
        acc_df = acc_df.copy()
        acc_df["净值日期"] = pd.to_datetime(acc_df["净值日期"], errors="coerce").dt.date
        acc_df["累计净值"] = pd.to_numeric(acc_df["累计净值"], errors="coerce")
        df = unit_df.merge(acc_df, on="净值日期", how="outer")
    else:
        df = unit_df

    df = df.sort_values("净值日期").reset_index(drop=True)
    return df


def fetch_money_fund_history_em(symbol: str, *, timeout_sec: int = 15, sleep_sec: float = 0.05) -> pd.DataFrame:
    """
    货币基金：东财 f10/lsjz 返回的是「每万份收益」「7日年化收益率」。
    这里额外构造一个可用于收益分析的「模拟复权净值」(从 1.0 开始累计)。
    """
    url = "https://api.fund.eastmoney.com/f10/lsjz"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Referer": f"https://fundf10.eastmoney.com/jjjz_{symbol}.html",
        "Host": "api.fund.eastmoney.com",
    }

    def _get(page_index: int) -> dict:
        params = {
            "fundCode": symbol,
            "pageIndex": str(page_index),
            "pageSize": "20",
            "startDate": "",
            "endDate": "",
            "_": round(time.time() * 1000),
        }
        r = requests.get(url, params=params, headers=headers, timeout=timeout_sec)
        r.raise_for_status()
        return r.json()

    js_first = _get(1)
    total_count = int(js_first.get("TotalCount", 0) or 0)
    if total_count <= 0 or not js_first.get("Data") or not js_first["Data"].get("LSJZList"):
        raise RuntimeError(f"money: empty response (TotalCount={total_count})")

    total_page = int(math.ceil(total_count / 20))
    items = []
    for page in range(1, total_page + 1):
        js = js_first if page == 1 else _get(page)
        items.extend(js["Data"]["LSJZList"])
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    df = pd.DataFrame(items)
    df = df.rename(
        columns={
            "FSRQ": "净值日期",
            "DWJZ": "每万份收益",
            "LJJZ": "7日年化收益率",
            "SGZT": "申购状态",
            "SHZT": "赎回状态",
        }
    )
    keep_cols = ["净值日期", "每万份收益", "7日年化收益率", "申购状态", "赎回状态"]
    df = df[keep_cols].copy()
    df["净值日期"] = pd.to_datetime(df["净值日期"], errors="coerce").dt.date
    df["每万份收益"] = pd.to_numeric(df["每万份收益"], errors="coerce")
    df["7日年化收益率"] = pd.to_numeric(df["7日年化收益率"], errors="coerce")
    df = df.sort_values("净值日期").reset_index(drop=True)

    # 构造可分析的净值序列
    daily_ret = (df["每万份收益"] / 10000.0).fillna(0.0)
    df["模拟日收益率"] = daily_ret
    df["模拟复权净值"] = (1.0 + daily_ret).cumprod()
    return df


def fetch_fund_nav_history_em(
    symbol: str,
    *,
    max_retries: int = 3,
    sleep_sec: float = 0.3,
) -> FetchResult:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            df = fetch_open_end_nav_history_em(symbol)
            return FetchResult(symbol=symbol, fund_type="open", nav_df=df)
        except Exception as e:
            last_err = e
            msg = str(e)
            is_money_like = ("Data_netWorthTrend is not defined" in msg) or ("Data_ACWorthTrend is not defined" in msg)
            if is_money_like or attempt == max_retries:
                try:
                    df = fetch_money_fund_history_em(symbol)
                    return FetchResult(symbol=symbol, fund_type="money", nav_df=df)
                except Exception as e2:
                    last_err = e2
            if sleep_sec > 0:
                time.sleep(sleep_sec * attempt)

    raise RuntimeError(f"failed to fetch fund {symbol}: {last_err}") from last_err


def _pick_nav_column(df: pd.DataFrame) -> str:
    if "累计净值" in df.columns and df["累计净值"].notna().any():
        return "累计净值"
    if "单位净值" in df.columns and df["单位净值"].notna().any():
        return "单位净值"
    if "模拟复权净值" in df.columns and df["模拟复权净值"].notna().any():
        return "模拟复权净值"
    raise ValueError("无法识别可用于分析的净值列")


def _max_drawdown(nav: pd.Series) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None]:
    nav = nav.dropna()
    if len(nav) < 2:
        return float("nan"), None, None
    nav = nav.astype(float)
    cummax = nav.cummax()
    dd = nav / cummax - 1.0
    end_idx = dd.idxmin()
    max_dd = float(dd.loc[end_idx])
    start_idx = nav.loc[:end_idx].idxmax()
    return max_dd, start_idx, end_idx


def compute_metrics(nav_df: pd.DataFrame) -> dict:
    df = nav_df.copy()
    df = df.dropna(subset=["净值日期"])
    df["净值日期"] = pd.to_datetime(df["净值日期"], errors="coerce")
    df = df.sort_values("净值日期")
    nav_col = _pick_nav_column(df)
    nav = pd.to_numeric(df[nav_col], errors="coerce").astype(float)
    nav.index = df["净值日期"]
    nav = nav.dropna()
    if len(nav) < 5:
        return {
            "起始日期": nav.index.min().date() if len(nav) else None,
            "结束日期": nav.index.max().date() if len(nav) else None,
            "样本数": int(len(nav)),
            "净值列": nav_col,
        }

    ret = nav.pct_change().dropna()
    ann_factor = 252.0
    total_ret = nav.iloc[-1] / nav.iloc[0] - 1.0
    ann_ret = (1.0 + total_ret) ** (ann_factor / max(len(ret), 1)) - 1.0
    ann_vol = float(ret.std(ddof=0) * math.sqrt(ann_factor))
    sharpe = float(ann_ret / ann_vol) if ann_vol and np.isfinite(ann_vol) else float("nan")
    max_dd, dd_start, dd_end = _max_drawdown(nav)

    return {
        "起始日期": nav.index.min().date(),
        "结束日期": nav.index.max().date(),
        "样本数": int(len(nav)),
        "净值列": nav_col,
        "最新净值": float(nav.iloc[-1]),
        "累计收益": float(total_ret),
        "年化收益": float(ann_ret),
        "年化波动": float(ann_vol),
        "夏普(无风险=0)": sharpe,
        "最大回撤": float(max_dd),
        "回撤开始": dd_start.date() if dd_start is not None else None,
        "回撤结束": dd_end.date() if dd_end is not None else None,
    }


def build_returns_wide(
    nav_map: dict[str, pd.DataFrame],
    *,
    end_date: pd.Timestamp | None = None,
    window_days: int = 365 * 3,
) -> pd.DataFrame:
    series_list = []
    for code, df in nav_map.items():
        tdf = df.copy()
        tdf = tdf.dropna(subset=["净值日期"])
        tdf["净值日期"] = pd.to_datetime(tdf["净值日期"], errors="coerce")
        tdf = tdf.sort_values("净值日期")
        nav_col = _pick_nav_column(tdf)
        nav = pd.to_numeric(tdf[nav_col], errors="coerce").astype(float)
        nav.index = tdf["净值日期"]
        nav = nav.dropna()
        if len(nav) < 10:
            continue
        if end_date is None:
            end_date = nav.index.max()
        start_date = end_date - pd.Timedelta(days=window_days)
        nav = nav.loc[nav.index >= start_date]
        if len(nav) < 30:
            continue
        ret = nav.pct_change()
        ret.name = code
        series_list.append(ret)

    if not series_list:
        return pd.DataFrame()
    return pd.concat(series_list, axis=1)


def write_excel_report(
    path: Path,
    *,
    manifest_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    corr_df: pd.DataFrame,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        manifest_df.to_excel(writer, index=False, sheet_name="holdings")
        summary_df.to_excel(writer, index=False, sheet_name="summary")
        if corr_df is not None and len(corr_df) > 0:
            corr_df.to_excel(writer, sheet_name="corr_daily")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="从汇智乾坤持仓表抓取东财基金历史净值并生成分析报告")
    p.add_argument(
        "--holdings-xlsx",
        type=Path,
        default=Path("汇智乾坤/当前持仓明细_导出.xlsx"),
        help="汇智乾坤导出的当前持仓明细 xlsx",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("汇智乾坤/fund_nav_em"),
        help="保存每只基金历史净值 csv 的目录",
    )
    p.add_argument(
        "--report-xlsx",
        type=Path,
        default=Path("汇智乾坤/fund_analysis_report.xlsx"),
        help="输出分析报表 xlsx",
    )
    p.add_argument(
        "--codes",
        type=str,
        default="",
        help="只抓取指定基金代码（逗号分隔，支持不补零）",
    )
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--sleep-sec", type=float, default=0.3, help="每只基金抓取间隔(秒)，降低被限流概率")
    p.add_argument("--corr-window-days", type=int, default=365 * 3, help="相关性计算窗口(自然日)")
    p.add_argument("--min-corr-days", type=int, default=120, help="相关性最少样本天数")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    holdings_xlsx: Path = args.holdings_xlsx
    if not holdings_xlsx.exists():
        raise FileNotFoundError(f"找不到持仓表: {holdings_xlsx}")

    holdings_df = read_holdings_xlsx(holdings_xlsx)
    manifest_df = build_fund_manifest(holdings_df)

    if args.codes:
        codes = [normalize_fund_code(x) for x in args.codes.split(",") if str(x).strip()]
        codes_set = set(codes)
        manifest_df = manifest_df[manifest_df["基金代码"].isin(codes_set)].reset_index(drop=True)
        if len(manifest_df) == 0:
            raise ValueError(f"--codes 过滤后为空: {sorted(codes_set)}")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(out_dir / "manifest.csv", index=False, encoding="utf-8-sig")

    nav_map: dict[str, pd.DataFrame] = {}
    rows = []
    for i, row in manifest_df.iterrows():
        code = str(row["基金代码"])
        name = str(row["基金名称"])
        print(f"[{i+1}/{len(manifest_df)}] 抓取 {code} {name} ...")
        res = fetch_fund_nav_history_em(code, max_retries=args.max_retries, sleep_sec=args.sleep_sec)
        nav_df = res.nav_df.copy()
        nav_df.insert(0, "基金代码", code)
        nav_df.insert(1, "基金名称", name)
        nav_df.insert(2, "基金类型", res.fund_type)
        nav_map[code] = nav_df
        nav_df.to_csv(out_dir / f"{code}.csv", index=False, encoding="utf-8-sig")

        metrics = compute_metrics(nav_df)
        metrics.update({"基金代码": code, "基金名称": name, "基金类型": res.fund_type})
        rows.append(metrics)

        if args.sleep_sec > 0:
            time.sleep(args.sleep_sec)

    summary_df = pd.DataFrame(rows)
    summary_df = summary_df.sort_values(["持有市值"], ascending=False) if "持有市值" in summary_df.columns else summary_df

    # 相关性（近N日窗口，按日收益率）
    returns_wide = build_returns_wide(nav_map, window_days=args.corr_window_days)
    if len(returns_wide) > 0:
        valid_cols = [c for c in returns_wide.columns if returns_wide[c].dropna().shape[0] >= args.min_corr_days]
        corr_df = returns_wide[valid_cols].corr() if valid_cols else pd.DataFrame()
    else:
        corr_df = pd.DataFrame()

    # 给 summary 补充持仓信息（方便一眼看懂）
    summary_df = summary_df.merge(
        manifest_df[["基金代码", "持有市值", "权重", "持有收益率"]],
        on="基金代码",
        how="left",
    )
    summary_df = summary_df.sort_values(["持有市值"], ascending=False)

    write_excel_report(args.report_xlsx, manifest_df=manifest_df, summary_df=summary_df, corr_df=corr_df)
    print(f"已保存历史净值: {out_dir}")
    print(f"已生成分析报表: {args.report_xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

