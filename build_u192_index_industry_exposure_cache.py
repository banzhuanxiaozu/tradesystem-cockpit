"""
Build U192 index -> SW industry exposure cache (point-in-time).

Input:
- Cached TuShare index_weight parquet files: 总量策略/data/cache/index_weight_u192/*.parquet
  Columns: index_code, con_code, trade_date, weight
- SW2 stock->industry map: 总量策略/data/industry/sw_industry_stocks.pkl

Output:
- 总量策略/data/cache/index_industry_exposure_u192/{CODE}.parquet
  Columns: code, trade_date, industry, weight
  - code: internal index code used by this project (e.g. 930986, 000300, H30182)
  - trade_date: int YYYYMMDD (from index_weight.trade_date)
  - industry: SW industry (matches market_structure keys)
  - weight: summed constituent weights by industry (same unit as index_weight.weight, usually percent)

Notes:
- No lookahead: exposures are stored per trade_date snapshot; downstream uses as-of <= decision_date.
- Missing stock->industry mapping drops that constituent; a per-index coverage ratio is reported.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def _code6_from_tscode(ts_code: str) -> str:
    s = str(ts_code).strip()
    if not s:
        return ""
    s = s.split(".", 1)[0]
    s = "".join([c for c in s if c.isalnum()])
    if s.isdigit():
        return s.zfill(6)
    return s.upper()


def _stock6_from_con_code(con_code: str) -> str:
    s = str(con_code).strip()
    if not s:
        return ""
    s = s.split(".", 1)[0]
    s = "".join([c for c in s if c.isdigit()])
    if not s:
        return ""
    return s.zfill(6)


def _load_stock_industry_map(path: str) -> Dict[str, str]:
    df = pd.read_pickle(path)
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError(f"invalid sw_industry_stocks.pkl: {path}")
    if not {"代码", "行业"}.issubset(set(df.columns)):
        raise ValueError(f"sw_industry_stocks.pkl missing columns: {df.columns.tolist()}")
    codes = df["代码"].astype(str).map(lambda x: str(x).strip()).str.replace(r"\.0$", "", regex=True)
    codes = codes.map(lambda x: str(x).zfill(6) if str(x).isdigit() else str(x))
    inds = df["行业"].astype(str).map(lambda x: str(x).strip())
    return dict(zip(codes.tolist(), inds.tolist()))


def _build_one(
    *,
    in_path: Path,
    out_dir: Path,
    stock_to_industry: Dict[str, str],
    verbose: bool = False,
) -> Tuple[str, Optional[Path], Dict[str, object]]:
    df = pd.read_parquet(in_path)
    for col in ["index_code", "con_code", "trade_date", "weight"]:
        if col not in df.columns:
            raise ValueError(f"{in_path.name} missing column: {col}")
    if df.empty:
        return "", None, {"status": "empty"}

    index_code = str(df["index_code"].iloc[0])
    code = _code6_from_tscode(index_code)
    if not code:
        return "", None, {"status": "bad_index_code", "index_code": index_code}

    con6 = df["con_code"].astype(str).map(_stock6_from_con_code)
    df = df.assign(_con6=con6)
    df = df[df["_con6"].astype(str).str.len() == 6].copy()
    if df.empty:
        return code, None, {"status": "no_valid_constituents"}

    df["_industry"] = df["_con6"].map(stock_to_industry)

    w = pd.to_numeric(df["weight"], errors="coerce").astype(float)
    df["_w"] = w
    df = df[np.isfinite(df["_w"])].copy()
    if df.empty:
        return code, None, {"status": "no_valid_weights"}

    total_w = float(df["_w"].sum()) if np.isfinite(df["_w"].sum()) else np.nan
    mapped = df.dropna(subset=["_industry"]).copy()
    mapped_w = float(mapped["_w"].sum()) if not mapped.empty else 0.0
    coverage = float(mapped_w / total_w) if total_w and np.isfinite(total_w) else np.nan

    if mapped.empty:
        return code, None, {"status": "no_industry_mapping", "coverage": coverage}

    out = (
        mapped.groupby(["trade_date", "_industry"], as_index=False)["_w"]
        .sum()
        .rename(columns={"_industry": "industry", "_w": "weight"})
    )
    out.insert(0, "code", code)

    out_path = out_dir / f"{code}.parquet"
    out.to_parquet(out_path, index=False, compression="zstd")

    meta = {
        "status": "ok",
        "code": code,
        "index_code": index_code,
        "rows_in": int(len(df)),
        "rows_mapped": int(len(mapped)),
        "snapshots": int(out["trade_date"].nunique()),
        "first_trade_date": int(out["trade_date"].min()) if not out.empty else None,
        "last_trade_date": int(out["trade_date"].max()) if not out.empty else None,
        "coverage": float(coverage) if np.isfinite(coverage) else None,
        "out_path": str(out_path),
    }
    if verbose:
        print(meta)
    return code, out_path, meta


def main() -> int:
    p = argparse.ArgumentParser(description="Build U192 index->SW industry exposure cache from cached index_weight data")
    p.add_argument("--weights-dir", default="总量策略/data/cache/index_weight_u192")
    p.add_argument("--sw-map", default="总量策略/data/industry/sw_industry_stocks.pkl")
    p.add_argument("--out-dir", default="总量策略/data/cache/index_industry_exposure_u192")
    p.add_argument("--report-xlsx", default="", help="Optional: write a coverage report xlsx")
    p.add_argument("--limit", type=int, default=0, help="Optional: process only first N files (for debug)")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    weights_dir = Path(str(args.weights_dir))
    out_dir = Path(str(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    stock_to_industry = _load_stock_industry_map(str(args.sw_map))

    files = sorted(weights_dir.glob("*.parquet"))
    if int(args.limit) > 0:
        files = files[: int(args.limit)]
    if not files:
        raise FileNotFoundError(f"no parquet files under: {weights_dir}")

    rows = []
    ok = 0
    for f in files:
        code, out_path, meta = _build_one(in_path=f, out_dir=out_dir, stock_to_industry=stock_to_industry, verbose=bool(args.verbose))
        rows.append(meta)
        if meta.get("status") == "ok":
            ok += 1

    rep = pd.DataFrame(rows)
    rep = rep.sort_values(["status", "code"], ascending=[True, True])

    print(f"done: ok={ok}/{len(files)} -> {out_dir}")
    if str(args.report_xlsx).strip():
        out_xlsx = str(args.report_xlsx).strip()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_xlsx = f"归档_20260106_稳健版/xlsx/u192_index_industry_exposure_cache_report_{ts}.xlsx"
    rep.to_excel(out_xlsx, index=False)
    print(f"report -> {out_xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

