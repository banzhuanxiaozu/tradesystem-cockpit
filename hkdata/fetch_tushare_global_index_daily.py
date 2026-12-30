#!/usr/bin/env python3
# coding: utf-8
"""
使用 TuShare Pro 接口 `index_global` 拉取全球指数日线数据（默认恒生指数 HSI）。

示例：
    # 拉取恒生指数全历史（日线）并输出到默认路径
    python hkdata/fetch_tushare_global_index_daily.py

    # 指定指数代码与日期区间
    python hkdata/fetch_tushare_global_index_daily.py --ts-code HSI --start-date 20100101 --end-date 20251231

    # 自定义输出路径
    python hkdata/fetch_tushare_global_index_daily.py --output hkdata/raw/HSI_daily.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    import tushare as ts
except ImportError as exc:  # pragma: no cover
    raise SystemExit("未安装 tushare，请先执行 `pip install tushare`.") from exc

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
TOKEN_FILE = PROJECT_ROOT / ".tushare_token"
RAW_DIR = BASE_DIR / "raw"
PROCESSED_DIR = BASE_DIR / "processed"

DEFAULT_TS_CODE = "HSI"
DEFAULT_START_DATE = "19000101"
DEFAULT_FIELDS = "ts_code,trade_date,open,close,high,low,pre_close,change,pct_chg,swing,vol"


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("hkdata.tushare_global_index_daily")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def load_token(passed_token: Optional[str]) -> str:
    if passed_token:
        return passed_token.strip()

    env_token = os.getenv("TUSHARE_TOKEN")
    if env_token:
        return env_token.strip()

    if TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if token:
            return token

    raise SystemExit("未找到 Tushare token，请通过 --token 或环境变量/根目录 .tushare_token 提供。")


def normalize_date(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    cleaned = value.strip().replace("-", "")
    if len(cleaned) != 8 or not cleaned.isdigit():
        raise ValueError(f"日期格式错误: {value}，请使用 YYYYMMDD。")
    datetime.strptime(cleaned, "%Y%m%d")
    return cleaned


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="拉取 TuShare 全球指数日线数据（index_global）")
    parser.add_argument("--ts-code", default=DEFAULT_TS_CODE, help="指数代码（例如 HSI）")
    parser.add_argument("--start-date", help="开始日期 YYYYMMDD（默认全历史）")
    parser.add_argument("--end-date", help="结束日期 YYYYMMDD（默认今天）")
    parser.add_argument("--token", help="覆盖默认 token 来源")
    parser.add_argument("--limit", type=int, default=4000, help="单次请求最大行数（默认 4000）")
    parser.add_argument("--pause", type=float, default=0.25, help="分页请求间隔秒数（默认 0.25）")
    parser.add_argument("--fields", default=DEFAULT_FIELDS, help="返回字段列表（逗号分隔）")
    parser.add_argument("--output", help="自定义输出 CSV 路径（默认写入 hkdata/raw）")
    parser.add_argument("--processed", help="自定义输出 PKL 路径（默认写入 hkdata/processed）")
    return parser.parse_args(argv)


def derive_output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    ensure_dirs()
    if args.output:
        csv_path = Path(args.output).expanduser().resolve()
    else:
        if args.start_date == DEFAULT_START_DATE:
            csv_path = RAW_DIR / f"tushare_index_global_{args.ts_code}_all.csv"
        else:
            csv_path = RAW_DIR / f"tushare_index_global_{args.ts_code}_{args.start_date}_{args.end_date}.csv"

    if args.processed:
        pkl_path = Path(args.processed).expanduser().resolve()
    else:
        pkl_path = PROCESSED_DIR / f"{args.ts_code}_index_global_daily.pkl"

    return csv_path, pkl_path


def fetch_all_history(
    pro,
    ts_code: str,
    start_date: str,
    end_date: str,
    fields: str,
    limit: int,
    pause: float,
    logger: logging.Logger,
) -> pd.DataFrame:
    offset = 0
    frames: list[pd.DataFrame] = []
    while True:
        df = pro.query(
            "index_global",
            ts_code=ts_code,
            start_date=start_date,
            end_date=end_date,
            fields=fields,
            limit=limit,
            offset=offset,
        )
        df = pd.DataFrame(df)
        if df.empty:
            break
        for col in df.columns:
            if col in {"ts_code", "trade_date"}:
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce")
        frames.append(df)
        new_offset = offset + len(df)
        if new_offset == offset:
            logger.warning("分页偏移未推进（offset=%d），停止以避免死循环。", offset)
            break
        offset = new_offset
        logger.info("已拉取 %s：本次 %d 条，累计 %d 条", ts_code, len(df), offset)
        if pause > 0:
            time.sleep(pause)

    if not frames:
        return pd.DataFrame()

    merged = pd.concat(frames, ignore_index=True)
    if "trade_date" in merged.columns:
        merged = merged.drop_duplicates(subset=["trade_date"], keep="last")
        merged = merged.sort_values("trade_date")
    return merged


def to_processed_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = raw_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df = df.dropna(subset=["trade_date"]).sort_values("trade_date")

    rename_map = {
        "open": "开盘",
        "high": "最高",
        "low": "最低",
        "close": "收盘",
        "pre_close": "昨收",
        "change": "涨跌额",
        "pct_chg": "涨跌幅",
        "swing": "振幅",
        "vol": "成交量",
    }
    for src, dst in rename_map.items():
        if src in df.columns:
            df.rename(columns={src: dst}, inplace=True)

    df.set_index("trade_date", inplace=True)
    df.index.name = "日期"

    numeric_cols = ["开盘", "最高", "最低", "收盘", "昨收", "涨跌额", "涨跌幅", "振幅", "成交量"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    logger = setup_logger()

    try:
        args.start_date = normalize_date(args.start_date) or DEFAULT_START_DATE
        args.end_date = normalize_date(args.end_date) or datetime.now().strftime("%Y%m%d")
        token = load_token(args.token)
    except Exception as exc:
        logger.error("初始化失败: %s", exc)
        return 1

    ts.set_token(token)
    pro = ts.pro_api()

    try:
        raw_df = fetch_all_history(
            pro=pro,
            ts_code=args.ts_code,
            start_date=args.start_date,
            end_date=args.end_date,
            fields=args.fields,
            limit=max(1, int(args.limit)),
            pause=max(0.0, float(args.pause)),
            logger=logger,
        )
    except Exception as exc:  # pragma: no cover
        logger.error("Tushare 接口请求失败: %s", exc)
        return 1

    if raw_df.empty:
        logger.warning("接口返回空数据：ts_code=%s", args.ts_code)
        return 2

    csv_path, pkl_path = derive_output_paths(args)
    raw_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    processed_df = to_processed_dataframe(raw_df)
    processed_df.to_pickle(pkl_path)

    start = processed_df.index.min().strftime("%Y-%m-%d") if not processed_df.empty else "N/A"
    end = processed_df.index.max().strftime("%Y-%m-%d") if not processed_df.empty else "N/A"
    logger.info("数据已保存: %s（%d 条，%s ~ %s）", csv_path, len(raw_df), start, end)
    logger.info("处理后数据已保存: %s（%d 条）", pkl_path, len(processed_df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
