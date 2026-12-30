#!/usr/bin/env python3
"""
导出「趋势流动性比例」在近 N 年“绝对值阈值/分位阈值”的时间节点，并统计沪深300未来收益。

默认口径：
- 近 N 年：以两条序列共同可用的最后日期为结束日期，向前推 N 个自然年
- 阈值模式：
  - level：直接使用用户给定的绝对值（例如 60 / 80）
  - quantile：在窗口内按分位数计算阈值（例如 0.6 / 0.8 -> P60/P80）
- 时间节点：
  - cross_up：上穿事件日（从 < 阈值 变为 >= 阈值）
  - all：所有满足 >= 阈值 的日期

输出：
- events CSV：每个事件日/日期的指标值 + 沪深300未来 20/60/120 交易日收益
- summary CSV：按阈值与期限聚合的均值/中位数/胜率统计
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OutputPaths:
    events_csv: Path
    summary_csv: Path


def _map_threshold_mode(value: str) -> str:
    if value == "level":
        return "绝对值"
    if value == "quantile":
        return "分位数"
    return str(value)


def _localize_zh(
    events_df: pd.DataFrame, summary_df: pd.DataFrame, horizons: Sequence[int], method: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    date_col = "上穿日期" if method == "cross_up" else "日期"
    events_map: dict[str, str] = {
        "event_date": date_col,
        "threshold_label": "阈值标签",
        "threshold_mode": "阈值模式",
        "threshold_param": "阈值参数",
        "threshold_value": "阈值",
        "tlr_value": "趋势流动性比例",
        "hs300_close": "沪深300收盘价",
    }
    for h in horizons:
        events_map[f"hs300_fwd_{h}d"] = f"沪深300未来{h}交易日涨跌幅"

    summary_map: dict[str, str] = {
        "threshold_label": "阈值标签",
        "horizon_trading_days": "未来交易日",
        "n": "样本数",
        "mean_return": "平均收益",
        "median_return": "中位数收益",
        "win_rate": "胜率",
    }

    events_out = events_df.rename(columns=events_map)
    summary_out = summary_df.rename(columns=summary_map)

    # 值的本地化：阈值模式
    mode_col = events_map["threshold_mode"]
    if mode_col in events_out.columns:
        events_out[mode_col] = events_out[mode_col].map(_map_threshold_mode)

    meta = {
        "date_col": date_col,
        "events_pct_cols": [
            events_map.get(f"hs300_fwd_{h}d", f"沪深300未来{h}交易日涨跌幅") for h in horizons
        ],
        "summary_pct_cols": [summary_map["mean_return"], summary_map["median_return"], summary_map["win_rate"]],
        "events_sheet": "明细",
        "summary_sheet": "汇总",
    }
    meta["events_pct_cols"] = [c for c in meta["events_pct_cols"] if c in events_out.columns]
    meta["summary_pct_cols"] = [c for c in meta["summary_pct_cols"] if c in summary_out.columns]
    return events_out, summary_out, meta


def _resolve_data_dir(project_root: Path) -> Path:
    env_path = os.environ.get("DATA_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return (project_root / "总量策略" / "data").resolve()


def _load_trend_liquidity_ratio(data_dir: Path) -> pd.Series:
    path = data_dir / "market_indicators" / "trend_liquidity_ratio_latest.pkl"
    if not path.exists():
        raise FileNotFoundError(f"未找到趋势流动性比例文件: {path}")

    series = pd.read_pickle(path)
    if not isinstance(series, pd.Series):
        raise TypeError(f"趋势流动性比例数据类型异常，期望 Series，实际 {type(series)}: {path}")

    series = series.copy()
    series.index = pd.to_datetime(series.index, errors="coerce")
    series = series[~series.index.isna()]
    series = series.sort_index()
    series = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        raise ValueError(f"趋势流动性比例为空: {path}")
    return series


def _load_hs300_close(project_root: Path) -> pd.Series:
    path = project_root / "指数策略" / "csi_data" / "000300-沪深300指数.csv"
    if not path.exists():
        raise FileNotFoundError(f"未找到沪深300 CSV: {path}")

    df = pd.read_csv(path)
    if "date" not in df.columns:
        raise ValueError(f"沪深300 CSV 缺少 date 列: {path}")
    if "close" not in df.columns:
        raise ValueError(f"沪深300 CSV 缺少 close 列: {path}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").set_index("date")
    close = pd.to_numeric(df["close"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if close.empty:
        raise ValueError(f"沪深300 close 序列为空: {path}")
    return close


def _compute_forward_returns(close: pd.Series, horizons: Sequence[int]) -> pd.DataFrame:
    out = pd.DataFrame(index=close.index)
    out["hs300_close"] = close
    for h in horizons:
        out[f"hs300_fwd_{h}d"] = close.shift(-h) / close - 1.0
    return out


def _cross_up_dates(series: pd.Series, threshold: float) -> pd.DatetimeIndex:
    above = series >= threshold
    # 使用 fill_value 避免 shift 引入 NaN，确保“上穿”事件日正确且无 dtype 警告
    prev_above = above.shift(1, fill_value=False)
    events = above & (~prev_above)
    return series.index[events]


def _pick_event_dates(series: pd.Series, threshold: float, method: str) -> pd.DatetimeIndex:
    if method == "cross_up":
        return _cross_up_dates(series, threshold)
    if method == "all":
        return series.index[series >= threshold]
    raise ValueError(f"未知 method: {method}")


def _safe_float(x: float) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _summarize(events_df: pd.DataFrame, thresholds: Iterable[str], horizons: Sequence[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for label in thresholds:
        sub = events_df[events_df["threshold_label"] == label]
        for h in horizons:
            col = f"hs300_fwd_{h}d"
            values = pd.to_numeric(sub[col], errors="coerce").dropna()
            if values.empty:
                rows.append(
                    {
                        "threshold_label": label,
                        "horizon_trading_days": h,
                        "n": 0,
                        "mean_return": np.nan,
                        "median_return": np.nan,
                        "win_rate": np.nan,
                    }
                )
                continue
            rows.append(
                {
                    "threshold_label": label,
                    "horizon_trading_days": h,
                    "n": int(values.shape[0]),
                    "mean_return": _safe_float(values.mean()),
                    "median_return": _safe_float(values.median()),
                    "win_rate": _safe_float((values > 0).mean()),
                }
            )
    return pd.DataFrame(rows)


def _default_output_paths(project_root: Path, years: int, mode: str, method: str) -> OutputPaths:
    out_dir = (project_root / "results").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"tlr_{mode}_hs300_forward_returns_{years}y_{method}_{ts}"
    return OutputPaths(
        events_csv=out_dir / f"{base}.csv",
        summary_csv=out_dir / f"{base}_summary.csv",
    )


def _write_excel(
    events_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    xlsx_path: Path,
    *,
    events_sheet: str = "events",
    summary_sheet: str = "summary",
    date_col: str | None = None,
    events_pct_cols: Sequence[str] = (),
    summary_pct_cols: Sequence[str] = (),
):
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        events_df.to_excel(writer, index=False, sheet_name=events_sheet)
        summary_df.to_excel(writer, index=False, sheet_name=summary_sheet)

        ws_events = writer.sheets.get(events_sheet)
        ws_summary = writer.sheets.get(summary_sheet)
        if ws_events is not None:
            ws_events.freeze_panes = "A2"
            headers = [cell.value for cell in ws_events[1]]
            date_col_idx = None
            if date_col:
                try:
                    date_col_idx = headers.index(date_col) + 1
                except ValueError:
                    date_col_idx = 1
            else:
                date_col_idx = 1

            pct_cols = []
            if events_pct_cols:
                for idx, name in enumerate(headers):
                    if name in events_pct_cols:
                        pct_cols.append(idx + 1)
            else:
                for idx, name in enumerate(headers):
                    if not isinstance(name, str):
                        continue
                    if name.startswith("hs300_fwd_") or ("未来" in name and "涨跌幅" in name):
                        pct_cols.append(idx + 1)

            for row in ws_events.iter_rows(min_row=2):
                if date_col_idx and len(row) >= date_col_idx:
                    row[date_col_idx - 1].number_format = "yyyy-mm-dd"
                for col_idx in pct_cols:
                    if col_idx <= len(row):
                        row[col_idx - 1].number_format = "0.00%"

        if ws_summary is not None:
            ws_summary.freeze_panes = "A2"
            headers = [cell.value for cell in ws_summary[1]]
            pct_cols = []
            if summary_pct_cols:
                for idx, name in enumerate(headers):
                    if name in summary_pct_cols:
                        pct_cols.append(idx + 1)
            else:
                for idx, name in enumerate(headers):
                    if name in {"mean_return", "median_return", "win_rate", "平均收益", "中位数收益", "胜率"}:
                        pct_cols.append(idx + 1)
            for row in ws_summary.iter_rows(min_row=2):
                for col_idx in pct_cols:
                    if col_idx <= len(row):
                        row[col_idx - 1].number_format = "0.00%"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, default=10, help="近 N 年窗口（自然年）")
    parser.add_argument(
        "--lang",
        choices=["zh", "en"],
        default="zh",
        help="输出语言：zh=中文列名；en=英文列名",
    )
    parser.add_argument(
        "--mode",
        choices=["level", "quantile"],
        default="level",
        help="阈值模式：level=绝对值；quantile=分位数（基于窗口分布计算阈值）",
    )
    parser.add_argument(
        "--levels",
        type=float,
        nargs="+",
        default=[60, 80],
        help="绝对值阈值列表，例如 60 80",
    )
    parser.add_argument(
        "--quantiles",
        type=float,
        nargs="+",
        default=[0.6, 0.8],
        help="分位阈值列表，例如 0.6 0.8（仅 mode=quantile 时使用）",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[20, 60, 120],
        help="统计沪深300未来 N 个交易日收益，例如 20 60 120",
    )
    parser.add_argument(
        "--method",
        choices=["cross_up", "all"],
        default="cross_up",
        help="时间节点定义：cross_up=上穿事件日；all=所有满足阈值的日期",
    )
    parser.add_argument("--out-events", type=str, default="", help="事件明细 CSV 输出路径（可选）")
    parser.add_argument("--out-summary", type=str, default="", help="汇总统计 CSV 输出路径（可选）")
    parser.add_argument("--out-xlsx", type=str, default="", help="Excel 输出路径（可选，包含 events/summary 两个 sheet）")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    data_dir = _resolve_data_dir(project_root)
    tlr = _load_trend_liquidity_ratio(data_dir)
    hs300_close = _load_hs300_close(project_root)

    end_date = min(tlr.index.max(), hs300_close.index.max())
    start_date = end_date - pd.DateOffset(years=int(args.years))

    tlr_window = tlr.loc[(tlr.index >= start_date) & (tlr.index <= end_date)]
    if tlr_window.empty:
        raise ValueError(f"近 {args.years} 年窗口内趋势流动性比例为空: {start_date.date()} ~ {end_date.date()}")

    thresholds: list[tuple[str, float, float]] = []
    if args.mode == "quantile":
        for q in args.quantiles:
            qf = float(q)
            if not (0.0 < qf < 1.0):
                raise ValueError(f"quantile 必须在 (0,1) 内: {q}")
            thresholds.append((f"P{int(round(qf * 100)):02d}", qf, float(tlr_window.quantile(qf))))
    else:
        for level in args.levels:
            lv = float(level)
            thresholds.append((f"L{lv:g}", lv, lv))

    hs300_fwd = _compute_forward_returns(hs300_close, args.horizons)

    event_rows: list[pd.DataFrame] = []
    for label, param, thr in thresholds:
        event_dates = _pick_event_dates(tlr, thr, args.method)
        event_dates = event_dates[(event_dates >= start_date) & (event_dates <= end_date)]
        if len(event_dates) == 0:
            continue

        df = pd.DataFrame(index=pd.DatetimeIndex(event_dates, name="event_date"))
        df["threshold_label"] = label
        df["threshold_mode"] = args.mode
        df["threshold_param"] = param
        df["threshold_value"] = thr
        df["tlr_value"] = tlr.reindex(event_dates).values
        df = df.join(hs300_fwd, how="left")
        event_rows.append(df.reset_index())

    if event_rows:
        events_df = pd.concat(event_rows, ignore_index=True)
    else:
        events_df = pd.DataFrame(
            columns=[
                "event_date",
                "threshold_label",
                "threshold_mode",
                "threshold_param",
                "threshold_value",
                "tlr_value",
                "hs300_close",
                *[f"hs300_fwd_{h}d" for h in args.horizons],
            ]
        )

    # 排序输出
    if not events_df.empty and "event_date" in events_df.columns:
        events_df["event_date"] = pd.to_datetime(events_df["event_date"], errors="coerce")
        events_df = events_df.dropna(subset=["event_date"]).sort_values(["threshold_label", "event_date"])

    summary_df = _summarize(events_df, [label for label, _, _ in thresholds], args.horizons)

    default_paths = _default_output_paths(project_root, args.years, args.mode, args.method)
    events_path = Path(args.out_events).expanduser().resolve() if args.out_events else default_paths.events_csv
    summary_path = Path(args.out_summary).expanduser().resolve() if args.out_summary else default_paths.summary_csv
    events_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    export_events_df = events_df
    export_summary_df = summary_df
    excel_meta: dict | None = None
    csv_encoding = None

    if args.lang == "zh":
        export_events_df, export_summary_df, excel_meta = _localize_zh(
            events_df, summary_df, args.horizons, args.method
        )
        csv_encoding = "utf-8-sig"

    export_events_df.to_csv(events_path, index=False, encoding=csv_encoding)
    export_summary_df.to_csv(summary_path, index=False, encoding=csv_encoding)

    xlsx_path: Path | None = None
    if args.out_xlsx:
        xlsx_path = Path(args.out_xlsx).expanduser().resolve()
        if excel_meta is None:
            _write_excel(export_events_df, export_summary_df, xlsx_path)
        else:
            _write_excel(
                export_events_df,
                export_summary_df,
                xlsx_path,
                events_sheet=excel_meta.get("events_sheet", "events"),
                summary_sheet=excel_meta.get("summary_sheet", "summary"),
                date_col=excel_meta.get("date_col"),
                events_pct_cols=excel_meta.get("events_pct_cols", ()),
                summary_pct_cols=excel_meta.get("summary_pct_cols", ()),
            )

    print("完成导出：")
    print(f"- 数据窗口: {start_date.date()} ~ {end_date.date()} (近 {args.years} 年)")
    print(f"- 阈值模式: {args.mode}")
    for label, param, thr in thresholds:
        cnt = int((events_df["threshold_label"] == label).sum()) if not events_df.empty else 0
        if args.mode == "quantile":
            print(f"- {label} 分位: {param:.4f} | 阈值: {thr:.6f} | 事件数: {cnt}")
        else:
            print(f"- {label} 绝对值阈值: {thr:g} | 事件数: {cnt}")
    print(f"- events: {events_path}")
    print(f"- summary: {summary_path}")
    if xlsx_path is not None:
        print(f"- xlsx: {xlsx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
