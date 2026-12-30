"""
检查：TuShare index_weight 权重快照的 trade_date 是否“点时”覆盖交易明细日期。

定义（避免未来信息）：
- 对每条交易，以【买入日期】为基准，匹配最近一期满足 weight_trade_date <= buy_date 的权重快照（asof match）。
- 同时统计 exact match（weight_trade_date == buy_date）仅用于观测，不作为必须条件。

输出：
- 每个指数的覆盖率、缺失笔数（买入日早于首个权重快照）、asof 滞后天数分布
- 缺失交易清单（用于进一步清洗/兜底策略）
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


def _safe_filename(ts_code: str) -> str:
    return ts_code.replace("/", "_").replace("\\", "_").replace(":", "_").replace(".", "_")


def _find_latest_coverage_xlsx(default_dir: Path) -> Path | None:
    if not default_dir.exists():
        return None
    files = sorted(default_dir.glob("u192_index_weight_coverage_*.xlsx"))
    return files[-1] if files else None


def _to_dt(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.normalize()


def main() -> None:
    p = argparse.ArgumentParser(description="检查 U192 指数权重快照 trade_date 覆盖交易明细日期（点时 asof）")
    p.add_argument(
        "--trades-xlsx",
        default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx",
        help="交易明细 xlsx（需含：指数代码、指数名称、买入日期）",
    )
    p.add_argument(
        "--coverage-xlsx",
        default="",
        help="scan_u192_index_weight_coverage.py 生成的覆盖报告；为空则自动取最新",
    )
    p.add_argument(
        "--weight-cache-dir",
        default="总量策略/data/cache/index_weight_u192",
        help="权重缓存目录（parquet，每个 ts_code 一个文件）",
    )
    p.add_argument(
        "--out-xlsx",
        default="",
        help="输出报告路径（xlsx）；为空则写入归档目录",
    )
    args = p.parse_args()

    trades_xlsx = Path(str(args.trades_xlsx))
    if not trades_xlsx.exists():
        raise FileNotFoundError(trades_xlsx)

    coverage_xlsx = Path(str(args.coverage_xlsx)) if str(args.coverage_xlsx).strip() else None
    if coverage_xlsx is None:
        default_dir = Path("归档_20260106_稳健版/xlsx")
        coverage_xlsx = _find_latest_coverage_xlsx(default_dir)
    if coverage_xlsx is None or not coverage_xlsx.exists():
        raise FileNotFoundError(
            "未找到 coverage_xlsx，请先运行 scan_u192_index_weight_coverage.py，或通过 --coverage-xlsx 指定文件"
        )

    weight_cache_dir = Path(str(args.weight_cache_dir))
    if not weight_cache_dir.exists():
        raise FileNotFoundError(weight_cache_dir)

    out_xlsx = str(args.out_xlsx).strip()
    if not out_xlsx:
        out_dir = Path("归档_20260106_稳健版/xlsx")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_xlsx = str(out_dir / "u192_index_weight_trade_date_coverage.xlsx")

    # load mapping raw_code -> selected_ts_code (only ok)
    cov = pd.read_excel(coverage_xlsx, sheet_name="coverage", dtype=str)
    cov = cov.fillna("")
    cov_ok = cov[cov["status"] == "ok"].copy()
    raw_to_ts = dict(zip(cov_ok["raw_code"].astype(str).str.strip(), cov_ok["selected_ts_code"].astype(str).str.strip()))

    # load trades
    t = pd.read_excel(trades_xlsx, dtype={"指数代码": str, "指数名称": str})
    for col in ("指数代码", "指数名称", "买入日期"):
        if col not in t.columns:
            raise ValueError(f"交易明细缺少列: {col}")
    t["指数代码"] = t["指数代码"].astype(str).str.strip()
    t["指数名称"] = t["指数名称"].astype(str).str.strip()
    t["买入日期_dt"] = _to_dt(t["买入日期"])
    t = t[t["买入日期_dt"].notna()].copy()

    # map to ts_code
    t["ts_code"] = t["指数代码"].map(raw_to_ts).fillna("")
    t_has_map = t[t["ts_code"] != ""].copy()
    t_no_map = t[t["ts_code"] == ""].copy()

    # per index coverage stats
    summary_rows: list[dict[str, Any]] = []
    missing_trades_rows: list[pd.DataFrame] = []

    for raw_code, g in t_has_map.groupby("指数代码"):
        ts_code = str(g["ts_code"].iloc[0])
        cache_file = weight_cache_dir / f"{_safe_filename(ts_code)}.parquet"
        if not cache_file.exists():
            # should not happen if scan succeeded
            summary_rows.append(
                dict(
                    raw_code=raw_code,
                    raw_name=str(g["指数名称"].iloc[0]),
                    ts_code=ts_code,
                    cache_file=str(cache_file),
                    trades=len(g),
                    exact_match_trades=0,
                    asof_match_trades=0,
                    missing_trades=len(g),
                    first_trade=str(g["买入日期_dt"].min().date()),
                    last_trade=str(g["买入日期_dt"].max().date()),
                    first_weight="",
                    last_weight="",
                    max_lag_days="",
                    p95_lag_days="",
                    note="cache_missing",
                )
            )
            missing_trades_rows.append(
                g.assign(reason="weight_cache_missing")[["指数代码", "指数名称", "买入日期", "卖出日期"]]
            )
            continue

        w = pd.read_parquet(cache_file, columns=["trade_date"]).dropna()
        w["trade_date_dt"] = pd.to_datetime(w["trade_date"].astype(str), format="%Y%m%d", errors="coerce").dt.normalize()
        w_dates = w["trade_date_dt"].dropna().drop_duplicates().sort_values()
        if w_dates.empty:
            summary_rows.append(
                dict(
                    raw_code=raw_code,
                    raw_name=str(g["指数名称"].iloc[0]),
                    ts_code=ts_code,
                    cache_file=str(cache_file),
                    trades=len(g),
                    exact_match_trades=0,
                    asof_match_trades=0,
                    missing_trades=len(g),
                    first_trade=str(g["买入日期_dt"].min().date()),
                    last_trade=str(g["买入日期_dt"].max().date()),
                    first_weight="",
                    last_weight="",
                    max_lag_days="",
                    p95_lag_days="",
                    note="weight_dates_empty",
                )
            )
            missing_trades_rows.append(
                g.assign(reason="weight_dates_empty")[["指数代码", "指数名称", "买入日期", "卖出日期"]]
            )
            continue

        w_df = pd.DataFrame({"weight_date_dt": w_dates.values})
        w_df = w_df.sort_values("weight_date_dt")

        trades_df = g[["指数代码", "指数名称", "买入日期", "卖出日期", "买入日期_dt"]].copy()
        trades_df = trades_df.sort_values("买入日期_dt")

        # exact match
        w_set = set(w_dates.tolist())
        exact_mask = trades_df["买入日期_dt"].isin(w_set)
        exact_cnt = int(exact_mask.sum())

        # asof match: merge_asof to find latest weight_date_dt <= buy_date_dt
        merged = pd.merge_asof(
            trades_df,
            w_df,
            left_on="买入日期_dt",
            right_on="weight_date_dt",
            direction="backward",
            allow_exact_matches=True,
        )
        asof_ok = merged["weight_date_dt"].notna()
        asof_cnt = int(asof_ok.sum())
        missing_cnt = int((~asof_ok).sum())

        lag_days = None
        if asof_cnt > 0:
            lag_days = (merged.loc[asof_ok, "买入日期_dt"] - merged.loc[asof_ok, "weight_date_dt"]).dt.days
            lag_days = lag_days.astype(int)

        summary_rows.append(
            dict(
                raw_code=raw_code,
                raw_name=str(g["指数名称"].iloc[0]),
                ts_code=ts_code,
                cache_file=str(cache_file),
                trades=len(g),
                exact_match_trades=exact_cnt,
                asof_match_trades=asof_cnt,
                missing_trades=missing_cnt,
                exact_match_rate=exact_cnt / len(g) if len(g) else 0.0,
                asof_match_rate=asof_cnt / len(g) if len(g) else 0.0,
                first_trade=str(g["买入日期_dt"].min().date()),
                last_trade=str(g["买入日期_dt"].max().date()),
                first_weight=str(w_dates.min().date()),
                last_weight=str(w_dates.max().date()),
                max_lag_days=int(lag_days.max()) if lag_days is not None and len(lag_days) else "",
                p95_lag_days=float(lag_days.quantile(0.95)) if lag_days is not None and len(lag_days) else "",
                note="",
            )
        )

        if missing_cnt > 0:
            miss_df = merged.loc[~asof_ok].copy()
            miss_df["reason"] = "no_weight_date_le_buy_date"
            missing_trades_rows.append(
                miss_df[["指数代码", "指数名称", "买入日期", "卖出日期", "reason"]]
            )

    # handle trades with no mapping
    if not t_no_map.empty:
        t_no_map_out = t_no_map.assign(reason="no_ts_code_mapping")[
            ["指数代码", "指数名称", "买入日期", "卖出日期", "reason"]
        ]
        missing_trades_rows.append(t_no_map_out)

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values(
            ["missing_trades", "asof_match_rate", "trades"], ascending=[False, True, False]
        )

    missing_trades = (
        pd.concat(missing_trades_rows, ignore_index=True) if missing_trades_rows else pd.DataFrame()
    )

    # global stats
    total_trades = len(t)
    total_mapped = len(t_has_map)
    total_unmapped = len(t_no_map)
    total_missing = int(summary["missing_trades"].sum()) if not summary.empty else 0
    total_asof_ok = total_mapped - total_missing

    meta = pd.DataFrame(
        [
            dict(
                total_trades=total_trades,
                mapped_trades=total_mapped,
                unmapped_trades=total_unmapped,
                asof_ok_trades=total_asof_ok,
                missing_trades=total_missing,
                asof_ok_rate=(total_asof_ok / total_trades) if total_trades else 0.0,
                coverage_xlsx=str(coverage_xlsx),
                weight_cache_dir=str(weight_cache_dir),
            )
        ]
    )

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        meta.to_excel(w, sheet_name="meta", index=False)
        summary.to_excel(w, sheet_name="per_index", index=False)
        if not missing_trades.empty:
            missing_trades.to_excel(w, sheet_name="missing_trades", index=False)

    print("done:", out_xlsx)
    print(meta.to_string(index=False))


if __name__ == "__main__":
    main()

