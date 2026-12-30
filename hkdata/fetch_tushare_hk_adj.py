#!/usr/bin/env python
# coding: utf-8
"""
Tushare 港股前复权数据拉取脚本，方便与 TinyShare 数据对比。

示例：
    python hkdata/fetch_tushare_hk_adj.py --ts-code 00005.HK --start-date 20240101 --end-date 20240722
    python hkdata/fetch_tushare_hk_adj.py --trade-date 20240722
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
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
OUTPUT_DIR = BASE_DIR / "raw"


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("hkdata.tushare_adj")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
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
    datetime.strptime(cleaned, "%Y%m%d")  # 验证合法性
    return cleaned


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="拉取 Tushare 港股前复权行情数据")
    parser.add_argument("--ts-code", help="股票代码，例如 00005.HK")
    parser.add_argument("--start-date", help="开始日期 YYYYMMDD")
    parser.add_argument("--end-date", help="结束日期 YYYYMMDD")
    parser.add_argument("--trade-date", help="交易日 YYYYMMDD，可用于拉取指定日期全市场")
    parser.add_argument("--token", help="覆盖默认 token 来源")
    parser.add_argument("--output", help="自定义输出 CSV 路径")
    return parser.parse_args(argv)


def derive_output_path(args: argparse.Namespace) -> Path:
    ensure_output_dir()
    if args.output:
        return Path(args.output).expanduser().resolve()
    if args.trade_date:
        return OUTPUT_DIR / f"tushare_hk_daily_adj_{args.trade_date}.csv"
    if args.ts_code:
        safe_code = args.ts_code.replace(".", "_")
        start = args.start_date or "start"
        end = args.end_date or "end"
        return OUTPUT_DIR / f"tushare_{safe_code}_{start}_{end}.csv"
    return OUTPUT_DIR / "tushare_hk_daily_adj.csv"


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    logger = setup_logger()

    try:
        args.start_date = normalize_date(args.start_date)
        args.end_date = normalize_date(args.end_date)
        args.trade_date = normalize_date(args.trade_date)
        token = load_token(args.token)
    except Exception as exc:
        logger.error("初始化失败: %s", exc)
        return 1

    if not args.ts_code and not args.trade_date:
        logger.error("请至少指定 --ts-code 或 --trade-date。")
        return 1

    ts.set_token(token)
    pro = ts.pro_api()

    try:
        if args.trade_date:
            logger.info("拉取交易日 %s 港股前复权数据...", args.trade_date)
            df = pro.hk_daily_adj(trade_date=args.trade_date)
        else:
            logger.info(
                "拉取股票 %s 前复权数据 [%s - %s]...",
                args.ts_code,
                args.start_date or "默认",
                args.end_date or "默认",
            )
            df = pro.hk_daily_adj(
                ts_code=args.ts_code,
                start_date=args.start_date,
                end_date=args.end_date,
            )
    except Exception as exc:  # pragma: no cover
        logger.error("Tushare 接口请求失败: %s", exc)
        return 1

    if df is None or df.empty:
        logger.warning("接口返回空数据。")
        return 2

    output_path = derive_output_path(args)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("数据已保存: %s，共 %d 条记录", output_path, len(df))
    logger.info("包含字段: %s", ", ".join(df.columns))
    return 0


if __name__ == "__main__":
    sys.exit(main())
