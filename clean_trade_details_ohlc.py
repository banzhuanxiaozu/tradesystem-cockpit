"""
清洗交易明细：仅保留“买入日 OHLC 完整”的交易记录。

动机：
- 你确认有一段历史期指数只有 close（缺 open/high/low）。
- 若这些缺失段参与生成交易明细或训练，会引入不可信的信号/指标。

规则（默认）：
- 买入日 open/high/low/close 必须齐全（允许英文列与中文列互为备份）：
  - 优先使用：买入日_open / 买入日_high / 买入日_low / 买入日_close
  - 若缺失则 fallback：买入日_开盘 / 买入日_最高 / 买入日_最低 / 买入日_收盘

输出：
- trades：清洗后的交易明细（保留原始全部列）
- removed：被剔除的交易（便于复核）
- summary：清洗统计

用法：
python3 clean_trade_details_ohlc.py \
  --in "交易明细_20260103_211114.xlsx" \
  --out "交易明细_20260103_211114_clean_ohlc.xlsx"
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def _coalesce_numeric(df: pd.DataFrame, primary: str, fallback: str) -> pd.Series:
    s1 = pd.to_numeric(df[primary], errors="coerce") if primary in df.columns else pd.Series(np.nan, index=df.index)
    s2 = pd.to_numeric(df[fallback], errors="coerce") if fallback in df.columns else pd.Series(np.nan, index=df.index)
    return s1.fillna(s2)


def build_buyday_ohlc_mask(df: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    open_ = _coalesce_numeric(df, "买入日_open", "买入日_开盘")
    high_ = _coalesce_numeric(df, "买入日_high", "买入日_最高")
    low_ = _coalesce_numeric(df, "买入日_low", "买入日_最低")
    close_ = _coalesce_numeric(df, "买入日_close", "买入日_收盘")
    mask = np.isfinite(open_) & np.isfinite(high_) & np.isfinite(low_) & np.isfinite(close_)
    aux = pd.DataFrame({"buyday_open": open_, "buyday_high": high_, "buyday_low": low_, "buyday_close": close_})
    return mask.astype(bool), aux


def main() -> int:
    parser = argparse.ArgumentParser(description="清洗交易明细：仅保留买入日OHLC完整的交易")
    parser.add_argument("--in", dest="in_path", default="交易明细_20260103_211114.xlsx")
    parser.add_argument("--sheet", default="trades")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    in_path = str(args.in_path)
    sheet = str(args.sheet)

    df = pd.read_excel(in_path, sheet_name=sheet)
    if df.empty:
        raise RuntimeError("交易明细为空")

    mask, aux = build_buyday_ohlc_mask(df)
    kept = df.loc[mask].copy()
    removed = df.loc[~mask].copy()

    # summary
    def _code_col(d: pd.DataFrame) -> pd.Series:
        if "指数代码" not in d.columns:
            return pd.Series(dtype=str)
        return d["指数代码"].astype(str)

    removed_by_code = (
        removed.assign(指数代码=_code_col(removed))
        .groupby("指数代码", dropna=False)
        .size()
        .reset_index(name="removed_trades")
        .sort_values("removed_trades", ascending=False)
    )

    summary_rows = [
        {"metric": "input_file", "value": Path(in_path).name},
        {"metric": "sheet", "value": sheet},
        {"metric": "rows_total", "value": int(len(df))},
        {"metric": "rows_kept", "value": int(len(kept))},
        {"metric": "rows_removed", "value": int(len(removed))},
        {"metric": "kept_ratio", "value": float(len(kept) / max(1, len(df)))},
    ]
    summary = pd.DataFrame(summary_rows)

    out_path = str(args.out).strip()
    if not out_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"交易明细_clean_ohlc_{ts}.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        kept.to_excel(writer, sheet_name="trades", index=False)
        removed.to_excel(writer, sheet_name="removed", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        removed_by_code.to_excel(writer, sheet_name="removed_by_code", index=False)
        aux.loc[~mask].reset_index(drop=True).to_excel(writer, sheet_name="removed_buyday_ohlc", index=False)

    print(f"OK -> {out_path}")
    print(summary.to_string(index=False))
    print("\nTop removed codes:")
    print(removed_by_code.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

