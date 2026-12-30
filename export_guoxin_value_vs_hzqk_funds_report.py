#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from 总量策略.utils.technical_indicators import TechnicalIndicators


NAV_COL_PRIORITY = ["累计净值", "单位净值", "模拟复权净值"]
TRADING_DAYS_PER_YEAR = 252.0


def normalize_fund_code(value) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if not s:
        return ""
    if s.endswith(".0"):
        s = s[:-2]
    s = s.replace(" ", "")
    # 提取六位数字（东财基金概况可能返回 “000218（前端）”）
    import re

    m = re.search(r"(\d{6})", s)
    if m:
        return m.group(1)
    if s.isdigit():
        return s.zfill(6)
    return s


def _import_akshare():
    try:
        import akshare as ak  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("缺少依赖 akshare，请先安装 requirements.txt") from e
    return ak


def pick_nav_col(df: pd.DataFrame) -> str:
    for col in NAV_COL_PRIORITY:
        if col in df.columns and df[col].notna().any():
            return col
    raise ValueError(f"找不到可用净值列，期望存在其一: {NAV_COL_PRIORITY}")


def load_fund_nav_series(csv_path: Path) -> tuple[pd.Series, str]:
    df = pd.read_csv(csv_path, dtype={"基金代码": str})
    date_col = "净值日期" if "净值日期" in df.columns else ("date" if "date" in df.columns else None)
    if date_col is None:
        raise ValueError(f"找不到日期列（净值日期/date）: {csv_path}")
    nav_col = pick_nav_col(df)
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[nav_col] = pd.to_numeric(df[nav_col], errors="coerce")
    df = df.dropna(subset=[date_col, nav_col]).sort_values(date_col)
    df = df.drop_duplicates(subset=[date_col], keep="last")
    s = df.set_index(date_col)[nav_col].astype(float)
    s.name = csv_path.stem
    return s, nav_col


def calc_max_drawdown(nav: pd.Series) -> float:
    nav = nav.dropna().astype(float)
    if len(nav) < 2:
        return float("nan")
    cummax = nav.cummax()
    dd = nav / cummax - 1.0
    return float(dd.min())


def calc_period_metrics(nav: pd.Series) -> dict:
    nav = nav.dropna().astype(float)
    if len(nav) < 2:
        return {
            "起始日期": nav.index.min().date() if len(nav) else None,
            "结束日期": nav.index.max().date() if len(nav) else None,
            "样本数": int(len(nav)),
        }

    ret = nav.pct_change().dropna()
    total_ret = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    n = max(len(ret), 1)
    ann_ret = float((1.0 + total_ret) ** (TRADING_DAYS_PER_YEAR / n) - 1.0)
    ann_vol = float(ret.std(ddof=0) * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(ret) >= 2 else float("nan")
    sharpe = float(ann_ret / ann_vol) if ann_vol and np.isfinite(ann_vol) else float("nan")
    return {
        "起始日期": nav.index.min().date(),
        "结束日期": nav.index.max().date(),
        "样本数": int(len(nav)),
        "最新净值": float(nav.iloc[-1]),
        "累计收益": total_ret,
        "年化收益": ann_ret,
        "年化波动": ann_vol,
        "夏普(无风险=0)": sharpe,
        "最大回撤": calc_max_drawdown(nav),
    }


def align_returns(
    fund_nav: pd.Series, idx_nav: pd.Series, *, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None
) -> pd.DataFrame:
    f = fund_nav.dropna().astype(float)
    i = idx_nav.dropna().astype(float)
    if start is not None:
        f = f.loc[f.index >= start]
        i = i.loc[i.index >= start]
    if end is not None:
        f = f.loc[f.index <= end]
        i = i.loc[i.index <= end]
    df = pd.concat([f.pct_change(), i.pct_change()], axis=1, join="inner")
    df.columns = ["fund_ret", "idx_ret"]
    df = df.dropna()
    return df


def calc_regression_stats(returns_df: pd.DataFrame) -> dict:
    """
    y = alpha + beta * x + eps
    这里用简单统计量等价实现（含截距）。
    """
    if returns_df is None or returns_df.empty:
        return {}

    y = returns_df["fund_ret"].astype(float)
    x = returns_df["idx_ret"].astype(float)
    if len(y) < 30:
        return {"回归样本数": int(len(y))}

    x_var = float(np.var(x, ddof=0))
    if not np.isfinite(x_var) or x_var <= 0:
        return {"回归样本数": int(len(y))}

    cov = float(np.cov(y, x, ddof=0)[0, 1])
    beta = cov / x_var
    alpha_daily = float(y.mean() - beta * x.mean())
    alpha_ann = float(alpha_daily * TRADING_DAYS_PER_YEAR)
    corr = float(y.corr(x))
    r2 = float(corr * corr) if np.isfinite(corr) else float("nan")

    resid = y - (alpha_daily + beta * x)
    te = float(resid.std(ddof=0) * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(resid) >= 2 else float("nan")
    ir = float(alpha_ann / te) if te and np.isfinite(te) else float("nan")

    # 传统跟踪误差：fund - index
    active = y - x
    te_active = float(active.std(ddof=0) * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(active) >= 2 else float("nan")

    up_mask = x > 0
    down_mask = x < 0
    up_capture = float(y[up_mask].mean() / x[up_mask].mean()) if up_mask.any() and x[up_mask].mean() != 0 else float("nan")
    down_capture = (
        float(y[down_mask].mean() / x[down_mask].mean()) if down_mask.any() and x[down_mask].mean() != 0 else float("nan")
    )
    hit_ratio = float((y > x).mean()) if len(y) else float("nan")

    return {
        "回归样本数": int(len(y)),
        "相关系数": corr,
        "Beta": beta,
        "Alpha(年化)": alpha_ann,
        "R2": r2,
        "跟踪误差TE(回归残差年化)": te,
        "信息比IR(Alpha/TE)": ir,
        "跟踪误差TE(fund-index年化)": te_active,
        "上涨捕获(均值比)": up_capture,
        "下跌捕获(均值比)": down_capture,
        "日胜率(>指数)": hit_ratio,
    }


def to_weekly_ohlc(daily_ohlc: pd.DataFrame) -> pd.DataFrame:
    if daily_ohlc.empty:
        return daily_ohlc
    df = daily_ohlc.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").set_index("date")
    weekly = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    weekly.index.name = "date"
    return weekly.reset_index()


def calc_adx_basictrend(ohlc: pd.DataFrame) -> pd.DataFrame:
    if ohlc.empty:
        return ohlc
    df = ohlc.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").set_index("date")

    base = df[["open", "high", "low", "close"]].copy()
    base = base.rename(columns={"open": "开盘", "high": "最高", "low": "最低", "close": "收盘"})
    base = TechnicalIndicators.calculate_ma(base, periods=[30, 60, 200])
    base = TechnicalIndicators.calculate_adx(base, n=14)
    base = TechnicalIndicators.calculate_basictrend(base)
    base = TechnicalIndicators.calculate_basictrend_short(base)

    out = df[["open", "high", "low", "close"]].copy()
    out["ADX"] = pd.to_numeric(base.get("ADX"), errors="coerce")
    out["BASICTREND"] = pd.to_numeric(base.get("BASICTREND"), errors="coerce").fillna(0).astype(int)
    out["BASICTREND_SHORT"] = pd.to_numeric(base.get("BASICTREND_SHORT"), errors="coerce").fillna(0).astype(int)
    return out.reset_index()


@dataclass(frozen=True)
class WindowConfig:
    name: str
    window_days: int | None  # None 表示全历史


def classify_bucket(row: pd.Series) -> str:
    name = str(row.get("基金名称") or "")
    ftype = str(row.get("基金类型(东财)") or "")
    tracking = str(row.get("跟踪标的") or "")

    code = normalize_fund_code(row.get("基金代码"))

    if code == "000509" or "货币" in ftype or "钱袋子" in name:
        return "现金/货基"
    if "债券" in ftype or "债券" in name or "美元债" in name:
        return "债券(含美元债)"
    if tracking == "黄金9999" or "黄金" in name:
        return "黄金"

    if "QDII" in ftype or "QDII" in name:
        if "纳斯达克" in name or "NASDAQ" in name.upper():
            return "海外-美股"
        if "日本" in name:
            return "海外-日本"
        if "越南" in name:
            return "海外-越南"
        if "恒生" in name or "港股" in name or "港股通" in name:
            return "海外-港股/港股通"
        return "海外-其他"

    if tracking and tracking != "该基金无跟踪标的":
        if any(k in tracking for k in ["沪深300", "中证800"]):
            return "A股宽基/策略"
        if any(k in tracking for k in ["红利", "高股息"]):
            return "红利/高股息"
        if any(k in tracking for k in ["煤炭", "钢铁", "化工", "食品", "绿色电力", "农业"]):
            return "A股行业主题"
        if "北证50" in tracking:
            return "A股-北交所"
        return "A股指数"

    if any(k in ftype for k in ["混合", "股票"]):
        return "A股主动"

    return "其他"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="国信价值(931052) vs 汇智乾坤 37基金：对比报告导出")
    p.add_argument("--manifest-csv", type=Path, default=Path("汇智乾坤/fund_nav_em/manifest.csv"))
    p.add_argument("--nav-dir", type=Path, default=Path("汇智乾坤/fund_nav_em"))
    p.add_argument("--fund-meta-xlsx", type=Path, default=Path("汇智乾坤/fund_index_rules_report.xlsx"))
    p.add_argument("--fund-indicators-xlsx", type=Path, default=Path("汇智乾坤/fund_indicators/fund_adx_basictrend_latest.xlsx"))
    p.add_argument("--out-xlsx", type=Path, default=Path("汇智乾坤/guoxin_value_vs_funds_report.xlsx"))
    p.add_argument("--out-md", type=Path, default=Path("汇智乾坤/guoxin_value_vs_funds_report.md"))
    p.add_argument("--min-days", type=int, default=120, help="相关/回归最少样本天数")
    p.add_argument("--index-code", type=str, default="931052", help="中证指数代码（默认国信价值）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = pd.read_csv(args.manifest_csv, dtype={"基金代码": str})
    manifest["基金代码"] = manifest["基金代码"].map(normalize_fund_code)

    # 基金元数据（基金类型/跟踪标的/基准），优先复用已生成的 fund_index_rules_report.xlsx
    meta_df = None
    if args.fund_meta_xlsx.exists():
        try:
            meta_df = pd.read_excel(args.fund_meta_xlsx, sheet_name="funds", dtype={"基金代码": str})
            meta_df["基金代码"] = meta_df["基金代码"].map(normalize_fund_code)
        except Exception:
            meta_df = None

    funds = manifest.copy()
    if meta_df is not None and not meta_df.empty:
        keep_cols = [c for c in ["基金代码", "基金类型(东财)", "跟踪标的", "业绩比较基准"] if c in meta_df.columns]
        funds = funds.merge(meta_df[keep_cols], on="基金代码", how="left")

    # 基金指标（ADX/BASICTREND 最新）
    if args.fund_indicators_xlsx.exists():
        ind_df = pd.read_excel(args.fund_indicators_xlsx, sheet_name="latest", dtype={"基金代码": str})
        ind_df["基金代码"] = ind_df["基金代码"].map(normalize_fund_code)
        funds = funds.merge(ind_df, on=["基金代码", "基金名称"], how="left", suffixes=("", "_ind"))

    # 1) 拉取国信价值指数历史（中证）
    ak = _import_akshare()
    end = pd.Timestamp.now().strftime("%Y%m%d")
    idx_hist = ak.stock_zh_index_hist_csindex(symbol=args.index_code, start_date="20070101", end_date=end)
    idx_hist = idx_hist.copy()
    idx_hist["日期"] = pd.to_datetime(idx_hist["日期"], errors="coerce")
    idx_hist = idx_hist.dropna(subset=["日期"]).sort_values("日期").drop_duplicates(subset=["日期"], keep="last")
    idx_hist = idx_hist.rename(columns={"日期": "date", "开盘": "open", "最高": "high", "最低": "low", "收盘": "close"})
    idx_hist[["open", "high", "low", "close"]] = idx_hist[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    idx_hist = idx_hist.dropna(subset=["date", "close"]).reset_index(drop=True)

    idx_nav = idx_hist.set_index("date")["close"].astype(float)
    idx_name = str(idx_hist["指数中文全称"].dropna().iloc[0]) if "指数中文全称" in idx_hist.columns else f"CSIndex {args.index_code}"

    # 指数指标
    idx_daily_ind = calc_adx_basictrend(idx_hist[["date", "open", "high", "low", "close"]])
    idx_weekly = to_weekly_ohlc(idx_hist[["date", "open", "high", "low", "close"]])
    idx_weekly_ind = calc_adx_basictrend(idx_weekly)

    latest_idx_daily = idx_daily_ind.tail(1).to_dict(orient="records")[0] if not idx_daily_ind.empty else {}
    latest_idx_weekly = idx_weekly_ind.tail(1).to_dict(orient="records")[0] if not idx_weekly_ind.empty else {}

    # 对比窗口：3年 + 全历史
    windows = [
        WindowConfig(name="3y", window_days=365 * 3),
        WindowConfig(name="full", window_days=None),
    ]

    # 2) 逐基金计算指标
    summary_rows = []
    returns_map_3y: dict[str, pd.Series] = {}
    returns_map_weekly_3y: dict[str, pd.Series] = {}

    end_date = idx_nav.index.max()
    for _, row in funds.iterrows():
        code = str(row["基金代码"])
        name = str(row["基金名称"])
        csv_path = args.nav_dir / f"{code}.csv"
        if not csv_path.exists():
            continue

        nav, nav_col = load_fund_nav_series(csv_path)

        fund_row_base = {
            "基金代码": code,
            "基金名称": name,
            "权重": row.get("权重"),
            "基金类型(东财)": row.get("基金类型(东财)"),
            "跟踪标的": row.get("跟踪标的"),
            "业绩比较基准": row.get("业绩比较基准"),
            "净值列": nav_col,
        }

        # 把最新趋势指标也带上
        for c in [
            "日线日期",
            "日线收盘",
            "日线ADX",
            "日线BASICTREND",
            "日线BASICTREND_SHORT",
            "周线日期",
            "周线收盘",
            "周线ADX",
            "周线BASICTREND",
            "周线BASICTREND_SHORT",
        ]:
            if c in funds.columns:
                fund_row_base[c] = row.get(c)

        for w in windows:
            if w.window_days is None:
                start = None
            else:
                start = (end_date - pd.Timedelta(days=w.window_days)).normalize()
            endw = end_date
            nav_w = nav.loc[nav.index <= endw]
            if start is not None:
                nav_w = nav_w.loc[nav_w.index >= start]

            metrics = calc_period_metrics(nav_w)
            prefix = f"{w.name}_"
            for k, v in metrics.items():
                fund_row_base[prefix + k] = v

            # 只在 3y 窗口做对比回归（更稳）
            if w.name == "3y":
                rets = align_returns(nav, idx_nav, start=start, end=endw)
                if len(rets) >= args.min_days:
                    reg = calc_regression_stats(rets)
                    for k, v in reg.items():
                        fund_row_base[f"3y_{k}"] = v

                # 记录用于相关矩阵
                nav3 = nav_w.dropna().astype(float)
                if len(nav3) >= args.min_days:
                    returns_map_3y[code] = nav3.pct_change()

                    # 周度收益（周五对齐）
                    weekly_nav = nav3.resample("W-FRI").last().dropna()
                    returns_map_weekly_3y[code] = weekly_nav.pct_change()

        summary_rows.append(fund_row_base)

    summary_df = pd.DataFrame(summary_rows)

    # 3) 相关矩阵（3y）
    idx_ret_3y = idx_nav.loc[idx_nav.index >= (end_date - pd.Timedelta(days=365 * 3))].pct_change()
    returns_wide = pd.concat({**returns_map_3y, f"INDEX_{args.index_code}": idx_ret_3y}, axis=1)
    corr_daily = returns_wide.corr(min_periods=args.min_days)

    weekly_idx = idx_nav.resample("W-FRI").last().dropna()
    weekly_idx_ret_3y = weekly_idx.loc[weekly_idx.index >= (end_date - pd.Timedelta(days=365 * 3))].pct_change()
    returns_wide_w = pd.concat({**returns_map_weekly_3y, f"INDEX_{args.index_code}": weekly_idx_ret_3y}, axis=1)
    corr_weekly = returns_wide_w.corr(min_periods=max(30, args.min_days // 5))

    # 4) 当前组合（按 manifest 权重）与指数的关系
    weights = manifest.set_index("基金代码")["权重"].astype(float)
    # 对齐到 3y returns_wide（不含指数列）
    fund_ret_wide = returns_wide.drop(columns=[f"INDEX_{args.index_code}"], errors="ignore")
    w_aligned = weights.reindex(fund_ret_wide.columns).fillna(0.0)
    # 每天按“可用基金”权重归一化
    denom = (~fund_ret_wide.isna()).mul(w_aligned, axis=1).sum(axis=1)
    port_ret = (fund_ret_wide.mul(w_aligned, axis=1).sum(axis=1) / denom).dropna()
    idx_ret_aligned = idx_ret_3y.reindex(port_ret.index).dropna()
    common = pd.concat([port_ret, idx_ret_aligned], axis=1, join="inner").dropna()
    common.columns = ["portfolio_ret", "idx_ret"]

    port_stats = {}
    if not common.empty and len(common) >= args.min_days:
        port_corr = float(common["portfolio_ret"].corr(common["idx_ret"]))
        beta = float(np.cov(common["portfolio_ret"], common["idx_ret"], ddof=0)[0, 1] / np.var(common["idx_ret"], ddof=0))
        port_stats = {
            "组合相关系数(3y)": port_corr,
            "组合Beta(3y)": beta,
            "组合样本数(3y)": int(len(common)),
        }

    # 5) 指数自身收益指标（3y/full）
    idx_metrics = []
    for w in windows:
        start = None if w.window_days is None else (end_date - pd.Timedelta(days=w.window_days)).normalize()
        nav_w = idx_nav.loc[idx_nav.index <= end_date]
        if start is not None:
            nav_w = nav_w.loc[nav_w.index >= start]
        m = calc_period_metrics(nav_w)
        idx_metrics.append({"窗口": w.name, **m})
    idx_metrics_df = pd.DataFrame(idx_metrics)

    # 衍生字段：bucket / 超额收益 / 重叠分数
    summary_df["bucket"] = summary_df.apply(classify_bucket, axis=1)
    idx_ann_3y = float("nan")
    if not idx_metrics_df.empty and (idx_metrics_df["窗口"] == "3y").any():
        idx_ann_3y = float(idx_metrics_df[idx_metrics_df["窗口"] == "3y"].iloc[0].get("年化收益"))
    if "3y_年化收益" in summary_df.columns and np.isfinite(idx_ann_3y):
        summary_df["3y_超额年化收益(相对指数)"] = summary_df["3y_年化收益"] - idx_ann_3y
    else:
        summary_df["3y_超额年化收益(相对指数)"] = np.nan
    if "3y_相关系数" in summary_df.columns and "3y_Beta" in summary_df.columns:
        summary_df["3y_overlap_score"] = summary_df["3y_相关系数"].abs() * summary_df["3y_Beta"].abs()
    else:
        summary_df["3y_overlap_score"] = np.nan

    bucket_weights = summary_df.groupby("bucket", dropna=False)["权重"].sum().reset_index()
    bucket_weights = bucket_weights.sort_values("权重", ascending=False).reset_index(drop=True)

    # 输出 Excel
    args.out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.out_xlsx, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="funds_compare")
        idx_hist.to_excel(writer, index=False, sheet_name="guoxin_hist")
        idx_daily_ind.to_excel(writer, index=False, sheet_name="guoxin_daily_ind")
        idx_weekly_ind.to_excel(writer, index=False, sheet_name="guoxin_weekly_ind")
        idx_metrics_df.to_excel(writer, index=False, sheet_name="guoxin_metrics")
        corr_daily.to_excel(writer, sheet_name="corr_daily_3y")
        corr_weekly.to_excel(writer, sheet_name="corr_weekly_3y")
        pd.DataFrame([port_stats]).to_excel(writer, index=False, sheet_name="portfolio_vs_guoxin")
        bucket_weights.to_excel(writer, index=False, sheet_name="bucket_weights")

    # 输出 Markdown（摘要 + 调仓框架）
    idx_3y_row = {}
    if not idx_metrics_df.empty and (idx_metrics_df["窗口"] == "3y").any():
        idx_3y_row = idx_metrics_df[idx_metrics_df["窗口"] == "3y"].iloc[0].to_dict()

    top_corr = summary_df.sort_values("3y_相关系数", ascending=False).head(10)[
        ["基金代码", "基金名称", "权重", "bucket", "跟踪标的", "3y_相关系数", "3y_Beta", "3y_Alpha(年化)"]
    ]
    low_corr = summary_df.sort_values("3y_相关系数", ascending=True).head(10)[
        ["基金代码", "基金名称", "权重", "bucket", "跟踪标的", "3y_相关系数", "3y_Beta", "3y_Alpha(年化)"]
    ]

    top_excess = (
        summary_df.dropna(subset=["3y_超额年化收益(相对指数)"])
        .sort_values("3y_超额年化收益(相对指数)", ascending=False)
        .head(10)[["基金代码", "基金名称", "权重", "bucket", "3y_年化收益", "3y_超额年化收益(相对指数)", "3y_最大回撤"]]
    )
    worst_excess = (
        summary_df.dropna(subset=["3y_超额年化收益(相对指数)"])
        .sort_values("3y_超额年化收益(相对指数)", ascending=True)
        .head(10)[["基金代码", "基金名称", "权重", "bucket", "3y_年化收益", "3y_超额年化收益(相对指数)", "3y_最大回撤"]]
    )

    high_overlap_neg_alpha = summary_df.dropna(subset=["3y_overlap_score", "3y_Alpha(年化)"]).copy()
    high_overlap_neg_alpha = high_overlap_neg_alpha[(high_overlap_neg_alpha["3y_overlap_score"] > 0.5) & (high_overlap_neg_alpha["3y_Alpha(年化)"] < 0)]
    high_overlap_neg_alpha = high_overlap_neg_alpha.sort_values("3y_overlap_score", ascending=False).head(12)[
        ["基金代码", "基金名称", "权重", "bucket", "跟踪标的", "3y_相关系数", "3y_Beta", "3y_Alpha(年化)"]
    ]

    md_lines = []
    md_lines.append(f"# 国信价值（{args.index_code}） vs 汇智乾坤37基金：对比报告\n")
    md_lines.append("免责声明：以下为数据驱动的研究/框架示例，不构成任何投资建议或保证。\n")
    md_lines.append("方法说明：回归为日频简单线性回归（含截距）y=alpha+beta*x；3y窗口以最近3自然年为主并取交集交易日。\n")
    md_lines.append(f"- 指数：{idx_name}\n")
    if idx_3y_row:
        md_lines.append(
            f"- 指数3y：年化收益={idx_3y_row.get('年化收益'):.3f} 年化波动={idx_3y_row.get('年化波动'):.3f} 最大回撤={idx_3y_row.get('最大回撤'):.3f} 样本数={idx_3y_row.get('样本数')}\n"
        )
    md_lines.append(f"- 指数最新（日线）：date={latest_idx_daily.get('date')} ADX={latest_idx_daily.get('ADX')} BASICTREND={latest_idx_daily.get('BASICTREND')}\n")
    md_lines.append(f"- 指数最新（周线）：date={latest_idx_weekly.get('date')} ADX={latest_idx_weekly.get('ADX')} BASICTREND={latest_idx_weekly.get('BASICTREND')}\n")
    if port_stats:
        md_lines.append(
            f"- 当前组合 vs 指数（3y）：corr={port_stats.get('组合相关系数(3y)'):.3f} beta={port_stats.get('组合Beta(3y)'):.2f} n={port_stats.get('组合样本数(3y)')}\n"
        )

    md_lines.append("\n## 当前持仓：按大类汇总（来自持仓权重）\n")
    md_lines.append(bucket_weights.to_markdown(index=False))

    md_lines.append("\n\n## 3年窗口：与国信价值相关性最高的10只\n")
    md_lines.append(top_corr.to_markdown(index=False))
    md_lines.append("\n\n## 3年窗口：与国信价值相关性最低的10只（更偏分散/对冲属性）\n")
    md_lines.append(low_corr.to_markdown(index=False))

    if not top_excess.empty and not worst_excess.empty:
        md_lines.append("\n\n## 3年窗口：年化收益相对国信价值“超额”Top10 / Bottom10\n")
        md_lines.append("\n### Top10\n")
        md_lines.append(top_excess.to_markdown(index=False))
        md_lines.append("\n\n### Bottom10\n")
        md_lines.append(worst_excess.to_markdown(index=False))

    if not high_overlap_neg_alpha.empty:
        md_lines.append("\n\n## 3年窗口：高重叠但相对指数 Alpha 为负（候选“腾挪空间”，仅供研究）\n")
        md_lines.append(high_overlap_neg_alpha.to_markdown(index=False))

    md_lines.append("\n\n## 调仓逻辑（FOF基金经理视角，框架示例）\n")
    md_lines.append(
        "\n"
        "1) 先定角色：国信价值是A股“质量价值/低估值”风格Beta。若把它作为核心仓位，"
        "应避免组合里同向仓位叠加过多（否则风格集中）。\n\n"
        "2) 冗余识别：优先看 `3y_相关系数` 与 `3y_Beta`。\n"
        "- 高相关&高Beta：更像同一条A股风险线（宽基增强、部分A股主动/行业指数）。\n"
        "- 低相关或低Beta：更像分散器/对冲（货基/债券/黄金/部分海外）。\n\n"
        "3) 三层结构：核心 / 卫星 / 对冲。\n"
        "- 核心：国信价值 +（可选）800自由现金流/红利低波，形成价值-分红中枢；\n"
        "- 卫星：行业主题与主动基金，用于表达阶段观点或获取超额；\n"
        "- 对冲：黄金、美元债、货基、海外权益，用于降低回撤与单市场依赖。\n\n"
        "4) 仓位阀门（用趋势而非预测）：\n"
        "- 国信价值周线 `BASICTREND=1` 且 `ADX` 上行（例如>25）：允许提高核心A股风险预算；\n"
        "- 周线 `BASICTREND=0` 且 `ADX` 上行：优先降低高重叠A股仓位，增加对冲层；\n"
        "- `ADX` 较低：震荡期，卫星仓位更轻，避免行业主题承载过多风险。\n\n"
        "5) 同向里挑更好的：在高重叠资金里，优先保留相对指数 `Alpha(年化)` 为正且 `TE` 可控的品种；"
        "高重叠且 Alpha 为负的品种，更适合作为调仓资金来源（见上表，需结合投资期限/赛道属性再确认）。\n"
    )

    md_lines.append("\n\n## 调仓逻辑（宏观对冲视角，框架示例）\n")
    md_lines.append(
        "\n"
        "宏观对冲的核心是：把组合拆成“国内权益风险因子 + 海外/商品/利率对冲因子”，并通过净暴露控制回撤。\n\n"
        "1) 因子映射（用现有持仓就能做）：\n"
        "- 国内权益（价值Beta）：国信价值及其高相关A股基金；\n"
        "- 通胀/尾部对冲：黄金（与国信价值低相关）；\n"
        "- 美元利率/信用对冲：美元债（与国信价值低相关）；\n"
        "- 海外权益分散：纳指/日本/越南/港股等（与国信价值相关性较低或中等）。\n\n"
        "2) 风险开关（仍建议用趋势信号）：\n"
        "- 国内权益趋势向上：降低对冲层（货基/美元债）占比，让权益暴露释放；\n"
        "- 国内权益趋势向下：提高对冲层占比，优先用低相关资产对冲净值回撤；\n"
        "- 海外权益也进入下跌趋势：对冲层更依赖黄金/货基，而非海外权益。\n\n"
        "3) 可执行的量化约束：\n"
        "- 把“组合 vs 国信价值”的 Beta 控制在目标区间（例如 0.4~0.8），避免隐性满仓A股；\n"
        "- 当 Beta 超上限：减高重叠A股仓位或增对冲层；当 Beta 过低：增加核心权益或减少对冲层。\n"
    )

    md_lines.append("\n\n输出文件：\n")
    md_lines.append(f"- Excel：`{args.out_xlsx}`\n")
    md_lines.append(f"- 明细：`{args.out_md}`\n")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"OK: {args.out_xlsx}")
    print(f"OK: {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
