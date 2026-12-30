"""
TuShare 数据更新命令行工具。

示例：
    python tushare/update_tushare_data.py stock-list --force
    python -m tushare.update_tushare_data daily --start-date 20100101
    python tushare/update_tushare_data.py intraday --freq 5min --start "20240101 09:30:00"
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

if __package__:
    from .market_data import TushareDataManager, TushareSettings
else:  # 脚本直接运行时的兼容处理
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    if str(repo_root) not in sys.path:
        sys.path.append(str(repo_root))
    from tushare.market_data import TushareDataManager, TushareSettings  # type: ignore  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning, module="tushare")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TuShare 数据更新工具")
    parser.add_argument("--token", help="显式指定 TuShare Token，若为空则依赖环境变量/默认路径")
    parser.add_argument("--data-root", help="自定义数据存储目录，默认 data/market_data")
    parser.add_argument("--log-level", default="INFO", help="日志等级，例如 INFO/DEBUG/WARNING")

    subparsers = parser.add_subparsers(dest="command", required=True)

    sp_stock = subparsers.add_parser("stock-list", help="更新 A 股列表（含退市）")
    sp_stock.add_argument("--force", action="store_true", help="忽略缓存强制刷新")

    sp_daily = subparsers.add_parser("daily", help="更新日线前复权数据")
    sp_daily.add_argument("--codes", nargs="+", help="指定 ts_code 列表，不填则更新全部")
    sp_daily.add_argument("--start-date", help="起始日期 YYYYMMDD")
    sp_daily.add_argument("--end-date", help="结束日期 YYYYMMDD，默认为当前日期")
    sp_daily.add_argument("--adj", default="qfq", help="复权方式，默认前复权")
    sp_daily.add_argument("--freq", default="D", help="周期，默认日线 D")
    sp_daily.add_argument("--workers", type=int, help="日线拉取线程数，默认 3")
    sp_daily.add_argument(
        "--min-interval",
        type=float,
        help="TuShare 调用最小间隔（秒），默认 0.2",
    )

    sp_intraday = subparsers.add_parser("intraday", help="更新分钟级数据")
    sp_intraday.add_argument("--codes", nargs="+", help="指定 ts_code 列表，不填则更新全部")
    sp_intraday.add_argument("--start", help="起始时间 YYYYMMDD 或 YYYYMMDD HH:MM:SS")
    sp_intraday.add_argument("--end", help="结束时间，默认当前时间")
    sp_intraday.add_argument("--freq", default="1min", help="分钟周期 1min/5min/15min/30min/60min")
    sp_intraday.add_argument("--adj", default="qfq", help="复权方式，默认前复权")

    return parser.parse_args()


def build_settings(args: argparse.Namespace) -> TushareSettings:
    overrides = {}
    if args.token:
        overrides["token"] = args.token.strip()
    if args.data_root:
        overrides["data_root"] = Path(args.data_root).expanduser().resolve()

    level = getattr(logging, args.log_level.upper(), logging.INFO)
    overrides["log_level"] = level

    workers = getattr(args, "workers", None)
    if workers is not None:
        overrides["daily_workers"] = max(1, workers)
    min_interval = getattr(args, "min_interval", None)
    if min_interval is not None:
        overrides["daily_min_interval"] = max(0.0, min_interval)

    return TushareSettings.from_env(**overrides)


def main() -> None:
    args = parse_args()
    settings = build_settings(args)
    manager = TushareDataManager(settings=settings)

    if args.command == "stock-list":
        manager.fetch_stock_list(force_refresh=args.force)
    elif args.command == "daily":
        if args.codes:
            logging.getLogger(__name__).warning(
                "当前日线更新按交易日批量拉取，参数 --codes 将被忽略。"
            )
        manager.update_daily_bars(
            ts_codes=None,
            start_date=args.start_date,
            end_date=args.end_date,
            adj=args.adj,
            freq=args.freq,
        )
    elif args.command == "intraday":
        manager.update_intraday_bars(
            ts_codes=args.codes,
            start=args.start,
            end=args.end,
            freq=args.freq,
            adj=args.adj,
        )
    else:
        raise ValueError(f"未知命令：{args.command}")


if __name__ == "__main__":
    main()
