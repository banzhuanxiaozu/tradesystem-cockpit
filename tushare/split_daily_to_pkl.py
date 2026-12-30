"""
将 TuShare 前复权日线数据拆分为单股票 `_daily.pkl` 文件。

功能特性：
- 默认读取 `data/market_data/daily/daily_qfq.parquet` 与 `adj_factor.parquet`。
- 只处理指定股票代码或全部代码，可按 `--since-date` 限定最早增量日期。
- 自动检测复权因子变化，必要时整段重写（依赖 metadata 的 `adj_factor_changed` 列表）。
- 输出列名与旧流程保持一致，并将价格四舍五入到两位小数。
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DAILY_DIR = PROJECT_ROOT / "data" / "market_data" / "daily"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "总量策略" / "data" / "processed"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "market_data" / "metadata.json"

BASE_COLUMNS = [
    "开盘",
    "收盘",
    "最高",
    "最低",
    "成交量",
    "成交额",
    "振幅",
    "涨跌幅",
    "涨跌额",
    "换手率",
    "总市值",
    "流通市值",
]


def _load_metadata(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logging.warning("metadata.json 解析失败，使用默认结构。")
    return {
        "daily": {},
        "intraday": {},
        "stock_list": {},
        "daily_summary": {},
        "adj_factor_summary": {},
    }


def _save_metadata(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _ensure_structure(metadata: dict) -> None:
    metadata.setdefault("daily", {})
    metadata.setdefault("intraday", {})
    metadata.setdefault("stock_list", {})
    metadata.setdefault("daily_summary", {})
    metadata.setdefault("adj_factor_summary", {})
    metadata["adj_factor_summary"].setdefault("latest_factor", {})
    metadata["daily_summary"].setdefault("adj_factor_changed", [])


def load_daily_qfq(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"找不到日线数据文件 {path}")
    return pd.read_parquet(path)


def get_stock_codes(
    daily_df: pd.DataFrame, limit_to: Optional[Sequence[str]] = None
) -> List[str]:
    codes = sorted(set(daily_df["ts_code"].unique()))
    if not limit_to:
        return codes
    targets = set(limit_to)
    missing = targets - set(codes)
    if missing:
        logging.warning("以下代码在日线数据中缺失：%s", ", ".join(sorted(missing)))
    return [code for code in codes if code in targets]


def prepare_stock_dataframe(
    stock_df: pd.DataFrame,
    *,
    precision: int,
    multiplier_amount: float,
) -> pd.DataFrame:
    df = stock_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
    df = df.sort_values("trade_date")

    df["振幅"] = np.where(
        df["pre_close"].abs() > 1e-12,
        (df["high_qfq"] - df["low_qfq"]) / df["pre_close"] * 100,
        0.0,
    )
    df["成交额"] = df["amount"] * multiplier_amount

    rename_map = {
        "open_qfq": "开盘",
        "close_qfq": "收盘",
        "high_qfq": "最高",
        "low_qfq": "最低",
        "vol": "成交量",
        "pct_chg": "涨跌幅",
        "change": "涨跌额",
    }
    df = df.rename(columns=rename_map)

    for col in ("换手率", "总市值", "流通市值"):
        if col not in df.columns:
            df[col] = pd.NA

    output_df = df.set_index("trade_date")[BASE_COLUMNS]

    for col in ("开盘", "收盘", "最高", "最低"):
        if col in output_df.columns:
            output_df[col] = output_df[col].round(precision)

    return output_df


def should_rewrite_full(
    ts_code: str,
    metadata: dict,
    forced_rewrite: bool,
) -> bool:
    if forced_rewrite:
        return True
    changed_list = metadata["daily_summary"].get("adj_factor_changed", [])
    return ts_code in changed_list


def process_stock(
    ts_code: str,
    stock_df: pd.DataFrame,
    output_dir: Path,
    *,
    precision: int,
    multiplier_amount: float,
    since_date: Optional[str],
    rewrite_full: bool,
) -> Tuple[Optional[pd.Timestamp], bool, int, bool]:
    """
    拆分并写入单只股票的数据。

    返回：(最新日期, 是否写入, 写入行数, 是否整段重写)。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{ts_code.split('.')[0]}_daily.pkl"

    new_df = prepare_stock_dataframe(
        stock_df, precision=precision, multiplier_amount=multiplier_amount
    )

    if since_date:
        cutoff = pd.to_datetime(since_date)
        new_df = new_df[new_df.index >= cutoff]
        if new_df.empty:
            return None, False, 0, rewrite_full

    wrote_data = False
    rows_written = 0

    if output_path.exists() and not rewrite_full:
        existing_df = pd.read_pickle(output_path)
        last_date = existing_df.index.max()
        new_rows = new_df[new_df.index > last_date]
        if new_rows.empty:
            logging.debug("股票 %s 已最新，跳过写入。", ts_code)
            return last_date, False, 0, False
        combined_df = pd.concat([existing_df, new_rows], axis=0)
        wrote_data = True
        rows_written = len(new_rows)
    else:
        combined_df = new_df
        wrote_data = True
        rows_written = len(new_df)

    combined_df.to_pickle(output_path)
    latest_date = combined_df.index.max()
    logging.debug(
        "股票 %s 写入完成（rewrite=%s，行数=%d，最新日期=%s）",
        ts_code,
        rewrite_full,
        rows_written,
        latest_date,
    )
    return latest_date, wrote_data, rows_written, rewrite_full

def update_metadata_summary(
    metadata: dict,
    *,
    processed_dates: Iterable[Optional[pd.Timestamp]],
    modified_codes: Iterable[str],
    rewritten_codes: Iterable[str],
) -> None:
    processed_dates = [d for d in processed_dates if d is not None]
    if processed_dates:
        metadata["daily_summary"]["last_trade_date"] = max(processed_dates).strftime(
            "%Y%m%d"
        )

    changed_list = metadata["daily_summary"].get("adj_factor_changed", [])
    remaining = [code for code in changed_list if code not in modified_codes]
    metadata["daily_summary"]["adj_factor_changed"] = remaining
    metadata.setdefault('adj_factor_summary', {})['changed_codes'] = remaining
    
    # 保存因除权而整段重写的股票列表，供周线/月线脚本使用
    rewritten_list = list(rewritten_codes)
    if rewritten_list:
        metadata["daily_summary"]["adj_factor_rewritten"] = rewritten_list
        logging.info("已记录 %d 支因除权重写的股票，供周线/月线脚本处理。", len(rewritten_list))
    
    latest_trade = metadata["daily_summary"].get("last_trade_date")
    if processed_dates or modified_codes:
        metadata["daily_summary"]["last_split_trade_date"] = latest_trade


def find_codes_with_factor_change(
    metadata: dict,
    current_factors: pd.DataFrame,
) -> List[str]:
    latest_factor_map = metadata["adj_factor_summary"].setdefault("latest_factor", {})
    changed_codes = set(metadata["daily_summary"].get("adj_factor_changed", []))

    for ts_code, group in current_factors.groupby("ts_code"):
        group_sorted = group.sort_values("trade_date")
        latest_factor = group_sorted["adj_factor"].iloc[-1]
        previous = latest_factor_map.get(ts_code)
        if previous is not None and not np.isclose(latest_factor, previous):
            changed_codes.add(ts_code)
        latest_factor_map[ts_code] = float(latest_factor)

    metadata["daily_summary"]["adj_factor_changed"] = sorted(changed_codes)
    return sorted(changed_codes)


def load_adj_factor(path: Path) -> pd.DataFrame:
    if not path.exists():
        logging.warning("未找到 adj_factor 文件：%s", path)
        return pd.DataFrame(columns=["ts_code", "trade_date", "adj_factor"])
    return pd.read_parquet(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="拆分 TuShare 日线数据为单股文件")
    parser.add_argument(
        "--daily-dir",
        default=str(DEFAULT_DAILY_DIR),
        help="TuShare 日线数据目录（包含 daily_qfq.parquet）",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="输出 `_daily.pkl` 目录",
    )
    parser.add_argument(
        "--metadata",
        default=str(DEFAULT_METADATA_PATH),
        help="metadata.json 路径",
    )
    parser.add_argument(
        "--codes",
        nargs="+",
        help="仅处理指定 ts_code 列表（例如 000001.SZ）",
    )
    parser.add_argument(
        "--since-date",
        help="只处理该日期之后的交易日（YYYYMMDD），可用于临时限制范围",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=2,
        help="价格列四舍五入的小数位数，默认 2 位",
    )
    parser.add_argument(
        "--amount-multiplier",
        type=float,
        default=1000.0,
        help="成交额放大系数，默认将 TuShare 的千元单位转换成元（乘以 1000）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="拆分并发线程数，默认 12",
    )
    parser.add_argument(
        "--force-rewrite",
        action="store_true",
        help="即使未检测到复权因子变更，也强制重写指定股票",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

    daily_dir = Path(args.daily_dir)
    output_dir = Path(args.output_dir)
    metadata_path = Path(args.metadata)

    metadata = _load_metadata(metadata_path)
    _ensure_structure(metadata)

    daily_qfq_path = daily_dir / "daily_qfq.parquet"
    adj_factor_path = daily_dir / "adj_factor.parquet"

    logging.info("读取日线数据：%s", daily_qfq_path)
    daily_df = load_daily_qfq(daily_qfq_path)

    logging.info("读取复权因子数据：%s", adj_factor_path)
    adj_df = load_adj_factor(adj_factor_path)
    changed_codes = find_codes_with_factor_change(metadata, adj_df)
    if changed_codes:
        logging.info("检测到复权因子变更的股票：%s", ", ".join(changed_codes))

    target_codes = get_stock_codes(daily_df, limit_to=args.codes)
    logging.info("共需处理 %d 支股票。", len(target_codes))
    target_set = set(target_codes)

    if args.codes:
        daily_df = daily_df[daily_df["ts_code"].isin(target_set)]

    code_to_group: Dict[str, pd.DataFrame] = {}
    for ts_code, stock_df in daily_df.groupby("ts_code", sort=False):
        if ts_code in target_set:
            code_to_group[ts_code] = stock_df

    if not code_to_group:
        logging.info("未找到可拆分的股票数据，流程结束。")
        metadata.setdefault('adj_factor_summary', {}).setdefault('changed_codes', [])
        _save_metadata(metadata_path, metadata)
        return

    max_trade_date = daily_df['trade_date'].max() if not daily_df.empty else None
    last_trade_date_meta = metadata['daily_summary'].get('last_trade_date')
    last_split_trade_date = metadata['daily_summary'].get('last_split_trade_date')
    pending_factor = metadata['daily_summary'].get('adj_factor_changed', [])
    skip_conditions = [
        not args.force_rewrite,
        not args.codes,
        args.since_date is None,
        not pending_factor,
        max_trade_date is not None,
        str(max_trade_date) == last_trade_date_meta,
        last_split_trade_date == last_trade_date_meta,
    ]
    if all(skip_conditions):
        logging.info('检测到无新增交易日且无除权变更，跳过拆分。')
        metadata.setdefault('adj_factor_summary', {}).setdefault('changed_codes', [])
        _save_metadata(metadata_path, metadata)
        return

    rewrite_flags = {
        code: should_rewrite_full(code, metadata, args.force_rewrite) for code in target_codes
    }

    workers = max(1, args.workers)
    logging.info("使用 %d 个线程拆分写入。", workers)

    processed_dates: List[pd.Timestamp] = []
    per_code_latest: Dict[str, pd.Timestamp] = {}
    modified_codes: List[str] = []
    rewritten_codes: List[str] = []  # 因除权而整段重写的股票列表
    rewrite_count = 0
    append_rows_total = 0
    append_count = 0
    skip_count = 0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_code: Dict = {}
        for ts_code in target_codes:
            stock_df = code_to_group.get(ts_code)
            if stock_df is None or stock_df.empty:
                continue
            rewrite_full = rewrite_flags.get(ts_code, False)
            if rewrite_full:
                logging.info("股票 %s 将整段重写。", ts_code)
            future = executor.submit(
                process_stock,
                ts_code,
                stock_df,
                output_dir,
                precision=args.precision,
                multiplier_amount=args.amount_multiplier,
                since_date=args.since_date,
                rewrite_full=rewrite_full,
            )
            future_to_code[future] = ts_code

        total = len(future_to_code)
        completed = 0
        log_step = max(1, total // 100) if total else 1

        for future in as_completed(future_to_code):
            ts_code = future_to_code[future]
            rewrite_full = rewrite_flags.get(ts_code, False)
            try:
                latest_date, wrote_flag, rows_written, actual_rewrite = future.result()
            except Exception as exc:  # noqa: BLE001
                logging.error("股票 %s 拆分失败：%s", ts_code, exc)
                continue

            if latest_date is not None:
                per_code_latest[ts_code] = latest_date
                processed_dates.append(latest_date)

            if wrote_flag:
                modified_codes.append(ts_code)
                if actual_rewrite:
                    rewrite_count += 1
                    rewritten_codes.append(ts_code)  # 记录因除权重写的股票
                else:
                    append_count += 1
                    append_rows_total += rows_written
            else:
                skip_count += 1

            completed += 1
            if total and (completed % log_step == 0 or completed == total):
                logging.info(
                    "拆分进度：%d/%d (%.1f%%)",
                    completed,
                    total,
                    completed * 100 / total,
                )

    for ts_code, latest_date in per_code_latest.items():
        metadata["daily"][ts_code] = latest_date.strftime("%Y%m%d")

    modified_codes = list(dict.fromkeys(modified_codes))
    rewritten_codes = list(dict.fromkeys(rewritten_codes))
    update_metadata_summary(
        metadata,
        processed_dates=processed_dates,
        modified_codes=modified_codes,
        rewritten_codes=rewritten_codes,
    )
    _save_metadata(metadata_path, metadata)

    logging.info(
        "拆分完成，处理股票数：%d，最新交易日：%s",
        len(per_code_latest),
        metadata["daily_summary"].get("last_trade_date"),
    )
    logging.info(
        "拆分统计：整段重写 %d 支，增量追加 %d 支（共追加 %d 行），跳过 %d 支。",
        rewrite_count,
        append_count,
        append_rows_total,
        skip_count,
    )


if __name__ == "__main__":
    main()
