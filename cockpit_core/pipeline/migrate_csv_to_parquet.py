#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把现有投资驾驶舱的 CSV 指数数据/指标数据迁移为统一的 Parquet 数据湖。

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/pipeline/migrate_csv_to_parquet.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cockpit_core.utils.paths import (
    ensure_dirs,
    index_csv_dir,
    index_indicators_csv_dir,
    index_enriched_parquet_path,
    index_metadata_path,
)
from cockpit_core.utils.io import read_csv_with_bom, write_parquet, write_json


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """统一列名为小写英文，保留中文业务字段作为后缀引用。"""
    rename_map = {
        "date": "trade_date",
        "日期": "trade_date",
        "open": "open",
        "开盘": "open",
        "close": "close",
        "收盘": "close",
        "high": "high",
        "最高": "high",
        "low": "low",
        "最低": "low",
        "volume": "volume",
        "成交量": "volume",
        "amount": "amount",
        "成交额": "amount",
        "振幅": "amplitude",
        "涨跌幅": "pct_change",
        "涨跌额": "change_amount",
        "指数代码": "index_code",
        "指数名称": "index_name",
        "盘前": "pre_close",
    }

    new_cols = []
    for c in df.columns:
        c_clean = c.strip().lower()
        if c_clean in rename_map:
            new_cols.append(rename_map[c_clean])
        else:
            new_cols.append(c_clean)
    df.columns = new_cols

    if "trade_date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["trade_date"]):
        df["trade_date"] = pd.to_datetime(df["trade_date"])

    # 强制关键字段类型，避免 Parquet 写入时类型推断失败
    for col in ["index_code", "index_name"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # 处理重复列名：保留第一个，后续重名为 col_1, col_2...
    cols = list(df.columns)
    seen = set()
    new_cols = []
    counts = {}
    for c in cols:
        if c in seen:
            counts[c] = counts.get(c, 1) + 1
            new_name = f"{c}_dup{counts[c] - 1}"
            new_cols.append(new_name)
        else:
            seen.add(c)
            new_cols.append(c)
    df.columns = new_cols

    return df


def migrate_index_ohlc() -> pd.DataFrame:
    """迁移指数日 K 线数据。"""
    src_dir = index_csv_dir()
    files = sorted(src_dir.glob("*.csv"))
    if not files:
        print(f"[warn] 未找到 CSV: {src_dir}")
        return pd.DataFrame()

    frames = []
    for f in tqdm(files, desc="迁移指数日K"):
        try:
            df = read_csv_with_bom(f)
            df = normalize_columns(df)
            frames.append(df)
        except Exception as e:
            print(f"[warn] 读取失败 {f.name}: {e}")

    ohlc = pd.concat(frames, ignore_index=True)
    ohlc = ohlc.sort_values(["index_code", "trade_date"]).reset_index(drop=True)

    dest = Path(__file__).resolve().parents[2] / "data_lake" / "raw" / "index_ohlc.parquet"
    write_parquet(ohlc, dest)
    print(f"[ok] 指数日K: {len(ohlc):,} 行 x {len(ohlc.columns)} 列 -> {dest}")
    return ohlc


def migrate_index_indicators() -> pd.DataFrame:
    """迁移带指标的指数数据。"""
    src_dir = index_indicators_csv_dir()
    files = sorted(src_dir.glob("*_indicators.csv"))
    if not files:
        print(f"[warn] 未找到指标 CSV: {src_dir}")
        return pd.DataFrame()

    frames = []
    for f in tqdm(files, desc="迁移指数指标"):
        try:
            df = read_csv_with_bom(f, low_memory=False)
            df = normalize_columns(df)
            frames.append(df)
        except Exception as e:
            print(f"[warn] 读取失败 {f.name}: {e}")

    enriched = pd.concat(frames, ignore_index=True)
    enriched = enriched.sort_values(["index_code", "trade_date"]).reset_index(drop=True)

    dest = index_enriched_parquet_path()
    write_parquet(enriched, dest)
    print(f"[ok] 指数指标: {len(enriched):,} 行 x {len(enriched.columns)} 列 -> {dest}")
    return enriched


def build_catalog(enriched: pd.DataFrame) -> dict:
    """构建指数目录元数据。"""
    if enriched.empty:
        return {}

    catalog = []
    for code, grp in enriched.groupby("index_code"):
        catalog.append({
            "index_code": code,
            "index_name": grp["index_name"].iloc[0] if "index_name" in grp.columns else "",
            "start_date": grp["trade_date"].min().strftime("%Y-%m-%d"),
            "end_date": grp["trade_date"].max().strftime("%Y-%m-%d"),
            "rows": len(grp),
        })

    meta = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "indices": catalog,
    }
    write_json(meta, index_metadata_path())
    print(f"[ok] 目录: {len(catalog)} 个指数 -> {index_metadata_path()}")
    return meta


def main() -> None:
    ensure_dirs()
    print("=== 开始迁移现有 CSV 数据 ===")

    migrate_index_ohlc()
    enriched = migrate_index_indicators()
    build_catalog(enriched)

    print("=== 迁移完成 ===")


if __name__ == "__main__":
    main()
