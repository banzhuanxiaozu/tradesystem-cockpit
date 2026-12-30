"""
审计交易明细（交易明细_*.xlsx）数据完整性：

重点检查：
1) 买入日 OHLC（open/high/low）是否缺失（中证部分指数历史段可能只有 close）
2) 买入价/卖出价 是否与 processed_data 的 close 精确一致（确认交易收益口径）

输出：
- Excel 报告（summary / missing_ohlc_by_code / missing_ohlc_samples / price_consistency）

用法示例：
python3 audit_trade_details_integrity.py \
  --trades "交易明细_20260103_211114.xlsx" \
  --processed-dir "指数策略/processed_data" \
  --out "归档_20260106_稳健版/xlsx/trade_details_integrity_audit.xlsx"
"""

from __future__ import annotations

import argparse
import glob
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _find_indicator_file(processed_dir: str, code: str) -> Optional[str]:
    code = str(code).strip()
    if not code:
        return None
    pat = str(Path(processed_dir) / f"{code}-*_indicators.csv")
    m = glob.glob(pat)
    if m:
        return m[0]
    pat = str(Path(processed_dir) / f"{code}*_indicators.csv")
    m = glob.glob(pat)
    return m[0] if m else None


def _load_close_map(processed_dir: str, codes: List[str]) -> Dict[str, pd.Series]:
    out: Dict[str, pd.Series] = {}
    for code in codes:
        path = _find_indicator_file(processed_dir, code)
        if not path:
            continue
        df = pd.read_csv(path, usecols=["date", "close"])
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).drop_duplicates("date", keep="last")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        out[str(code)] = df.set_index("date")["close"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="审计交易明细表单的 OHLC 缺失与价格一致性")
    parser.add_argument("--trades", default="交易明细_20260103_211114.xlsx")
    parser.add_argument("--processed-dir", default="指数策略/processed_data")
    parser.add_argument("--sheet", default="trades")
    parser.add_argument("--out", default="")
    parser.add_argument("--sample-rows", type=int, default=200, help="missing 交易样本抽样行数（0=不输出样本）")
    args = parser.parse_args()

    trades_path = str(args.trades)
    sheet = str(args.sheet)

    usecols = [
        "指数代码",
        "指数名称",
        "交易序号",
        "买入日期",
        "卖出日期",
        "买入价",
        "卖出价",
        "买入日_open",
        "买入日_high",
        "买入日_low",
        "买入日_close",
        "买入日_开盘",
        "买入日_最高",
        "买入日_最低",
        "买入日_收盘",
    ]
    df = pd.read_excel(trades_path, sheet_name=sheet, usecols=usecols)
    df["指数代码"] = df["指数代码"].astype(str)
    df["指数名称"] = df["指数名称"].astype(str)
    df["买入日期"] = pd.to_datetime(df["买入日期"], errors="coerce")
    df["卖出日期"] = pd.to_datetime(df["卖出日期"], errors="coerce")
    for c in [
        "买入价",
        "卖出价",
        "买入日_open",
        "买入日_high",
        "买入日_low",
        "买入日_close",
        "买入日_开盘",
        "买入日_最高",
        "买入日_最低",
        "买入日_收盘",
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # --- OHLC missing flags ---
    en_ohl_missing = df[["买入日_open", "买入日_high", "买入日_low"]].isna().all(axis=1)
    cn_ohl_missing = df[["买入日_开盘", "买入日_最高", "买入日_最低"]].isna().all(axis=1)
    both_ohl_missing = en_ohl_missing & cn_ohl_missing
    cn_only_missing = cn_ohl_missing & (~en_ohl_missing)

    # --- price consistency ---
    buy_eq_close = (df["买入价"] - df["买入日_close"]).abs() <= 1e-9

    # sell price vs processed_data close on sell date
    codes = sorted(df["指数代码"].dropna().unique().tolist())
    close_map = _load_close_map(str(args.processed_dir), codes)

    sell_close = np.full(len(df), np.nan, dtype=float)
    for code, s in close_map.items():
        idx = df["指数代码"] == code
        if not idx.any():
            continue
        sell_dates = df.loc[idx, "卖出日期"]
        sell_close[idx.to_numpy()] = s.reindex(sell_dates).to_numpy(dtype=float)

    sell_eq_close = np.isfinite(sell_close) & ((df["卖出价"].to_numpy(dtype=float) - sell_close).astype(float).round(12) == 0.0)
    sell_close_missing = ~np.isfinite(sell_close)

    # --- summary ---
    total_rows = int(len(df))
    summary_rows = [
        {"metric": "rows_total", "value": total_rows},
        {"metric": "buy_price_missing", "value": int(df["买入价"].isna().sum())},
        {"metric": "sell_price_missing", "value": int(df["卖出价"].isna().sum())},
        {"metric": "buy_eq_buyday_close_all", "value": bool(buy_eq_close.all())},
        {"metric": "sell_close_lookup_missing_rows", "value": int(sell_close_missing.sum())},
        {"metric": "sell_eq_sellday_close_all", "value": bool(sell_eq_close.all())},
        {"metric": "buyday_ohl_missing_en_rows", "value": int(en_ohl_missing.sum())},
        {"metric": "buyday_ohl_missing_cn_rows", "value": int(cn_ohl_missing.sum())},
        {"metric": "buyday_ohl_missing_both_rows", "value": int(both_ohl_missing.sum())},
        {"metric": "buyday_ohl_missing_cn_only_rows", "value": int(cn_only_missing.sum())},
    ]
    summary = pd.DataFrame(summary_rows)

    # --- per code breakdown for both-missing ---
    miss = df.loc[both_ohl_missing].copy()
    miss_by_code = (
        miss.groupby(["指数代码", "指数名称"])
        .agg(
            missing_trades=("交易序号", "count"),
            first_buy=("买入日期", "min"),
            last_buy=("买入日期", "max"),
        )
        .reset_index()
        .sort_values(["missing_trades", "指数代码"], ascending=[False, True])
    )

    # --- samples ---
    samples = pd.DataFrame()
    if int(args.sample_rows) > 0 and not miss.empty:
        n = min(int(args.sample_rows), len(miss))
        samples = miss[
            [
                "指数代码",
                "指数名称",
                "交易序号",
                "买入日期",
                "卖出日期",
                "买入价",
                "卖出价",
                "买入日_close",
            ]
        ].head(n)

    # --- price consistency detail ---
    price = pd.DataFrame(
        {
            "buy_price_eq_buyday_close": [bool(buy_eq_close.all())],
            "sell_price_eq_sellday_close": [bool(sell_eq_close.all())],
            "sell_close_lookup_missing_rows": [int(sell_close_missing.sum())],
        }
    )

    out_path = str(args.out).strip()
    if not out_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"trade_details_integrity_audit_{ts}.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        miss_by_code.to_excel(writer, sheet_name="missing_ohlc_by_code", index=False)
        if not samples.empty:
            samples.to_excel(writer, sheet_name="missing_ohlc_samples", index=False)
        price.to_excel(writer, sheet_name="price_consistency", index=False)

    print(f"OK -> {out_path}")
    print(summary.to_string(index=False))
    if not miss_by_code.empty:
        print("\nTop missing-ohlc codes:")
        print(miss_by_code.head(15).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
