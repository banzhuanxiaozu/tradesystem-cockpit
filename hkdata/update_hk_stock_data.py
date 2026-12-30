#!/usr/bin/env python
# coding: utf-8
"""
TinyShare 港股日线数据更新脚本。

功能概述：
1. 通过 TinyShare `hk_daily_ts` 接口拉取港股日线行情。
2. 支持命令行参数批量更新多只股票，自动合并历史数据。
3. 默认启用 8 线程并发处理，显著提升批量抓取速度（可通过参数调整）。
4. 将原始快照保存到 `hkdata/raw`，清洗后的数据持久化在 `hkdata/processed`。
5. 记录运行日志与时间戳，方便排障与任务调度。

用法示例：
    python hkdata/update_hk_stock_data.py --codes 00001.HK 00700.HK --start-date 20250801
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

try:
    import tinyshare as tns
except ImportError as exc:  # pragma: no cover - 运行时才会触发
    raise SystemExit(
        "未检测到 tinyshare 库。请先执行 `pip install tinyshare` 后再运行本脚本。"
    ) from exc

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "processed"
LOG_DIR = BASE_DIR / "logs"
TOKEN_FILE = BASE_DIR / ".tinyshare_token"
LAST_RUN_FILE = LOG_DIR / "last_run_timestamp.json"

_THREAD_LOCAL = threading.local()


def ensure_directories() -> None:
    """确保数据和日志目录存在。"""
    for path in (RAW_DATA_DIR, PROCESSED_DATA_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def setup_logger(level: str) -> logging.Logger:
    """配置日志输出到控制台和文件。"""
    ensure_directories()

    logger = logging.getLogger("hkdata.update")
    logger.setLevel(level.upper())

    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        file_handler = logging.FileHandler(LOG_DIR / "update_hk_stock_data.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def normalize_date(date_str: str, default: datetime) -> str:
    """支持 YYYYMMDD 或 YYYY-MM-DD 输入，返回 TinyShare 支持的 YYYYMMDD。"""
    if not date_str:
        return default.strftime("%Y%m%d")

    cleaned = date_str.replace("-", "").strip()
    if len(cleaned) != 8 or not cleaned.isdigit():
        raise ValueError(f"日期格式非法: {date_str}，请使用 YYYYMMDD。")

    # 验证日期有效性
    datetime.strptime(cleaned, "%Y%m%d")
    return cleaned


def normalize_ts_code(raw_code: str, logger: logging.Logger) -> Optional[str]:
    """格式化港股代码，确保形如 00001.HK。解析失败返回 None。"""
    if raw_code is None:
        return None

    code = str(raw_code).strip().upper()
    if not code or code.lower() == "nan":
        return None

    if "." in code:
        prefix, suffix = code.split(".", 1)
    else:
        prefix, suffix = code, "HK"

    prefix = "".join(ch for ch in prefix if ch.isalnum())
    suffix = "".join(ch for ch in suffix if ch.isalnum())

    if not prefix:
        logger.warning("股票代码解析失败（缺少前缀）：%s", raw_code)
        return None

    if prefix.isdigit():
        if len(prefix) > 5:
            logger.warning("股票代码 %s 超过 5 位，保持原样。", raw_code)
        prefix = prefix.zfill(5)

    if not suffix:
        suffix = "HK"

    return f"{prefix}.{suffix}"


def _append_unique(resolved: List[str], value: str, seen: set, logger: logging.Logger) -> None:
    """辅助函数：保持原始顺序去重并规范化代码。"""
    normalized = normalize_ts_code(value, logger)
    if normalized and normalized not in seen:
        resolved.append(normalized)
        seen.add(normalized)


def load_codes_from_file(path: Path, logger: logging.Logger) -> List[str]:
    """从文本/CSV/Excel 文件中读取代码列表。"""
    if not path.exists():
        raise FileNotFoundError(f"代码文件不存在: {path}")

    suffix = path.suffix.lower()
    codes: List[str] = []

    try:
        if suffix in {".txt"}:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped:
                        codes.append(stripped)
        elif suffix in {".csv"}:
            df = pd.read_csv(path, dtype=str)
            codes = _extract_codes_from_dataframe(df)
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(path, dtype=str)
            codes = _extract_codes_from_dataframe(df)
        else:
            # 默认按文本处理
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped:
                        codes.append(stripped)
    except Exception as exc:
        raise ValueError(f"读取股票代码文件失败: {path} ({exc})") from exc

    logger.debug("从文件 %s 读取到 %d 条代码", path, len(codes))
    return codes


def _extract_codes_from_dataframe(df: pd.DataFrame) -> List[str]:
    """尝试从 DataFrame 中提取股票代码列。"""
    if df.empty:
        return []

    candidates = []
    for col in df.columns:
        col_lower = str(col).lower()
        if "code" in col_lower or "ts_code" in col_lower or "证券代码" in str(col) or "代码" in str(col):
            candidates.append(col)

    target_col = candidates[0] if candidates else df.columns[0]
    series = df[target_col].astype(str)
    results: List[str] = []
    for raw in series:
        code = str(raw).strip()
        if not code or code.lower() == "nan":
            continue
        if code.endswith(".0"):
            code = code[:-2]
        results.append(code)
    return results


def resolve_codes(codes: Optional[List[str]], code_file: Optional[str],
                  limit: Optional[int], logger: logging.Logger) -> List[str]:
    """合并命令行中的股票代码，支持 --code-file 指定外部列表，并可限制数量。"""
    resolved: List[str] = []
    seen: set = set()

    if codes:
        for code in codes:
            _append_unique(resolved, code, seen, logger)

    if code_file:
        path = Path(code_file).expanduser().resolve()
        file_codes = load_codes_from_file(path, logger)
        for code in file_codes:
            _append_unique(resolved, code, seen, logger)

    if not resolved:
        raise SystemExit("未指定任何股票代码。请使用 --codes 或 --code-file。")

    if limit is not None:
        resolved = resolved[:limit]

    return resolved


def load_token(passed_token: Optional[str]) -> str:
    """按照优先级获取 TinyShare token。"""
    if passed_token:
        return passed_token.strip()

    env_token = os.getenv("TINYSHARE_TOKEN")
    if env_token:
        return env_token.strip()

    if TOKEN_FILE.exists():
        content = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if content:
            return content

    raise SystemExit(
        "缺少 TinyShare token。请通过 --token 传入，或设置环境变量 TINYSHARE_TOKEN，"
        "亦或在 hkdata/.tinyshare_token 中存放 token。"
    )


def create_client(token: str):
    """初始化 TinyShare 客户端。"""
    try:
        return tns.pro_api(token)
    except Exception as exc:
        raise SystemExit(f"TinyShare 客户端初始化失败，请检查 token 是否正确。错误: {exc}") from exc


def get_thread_client(token: str):
    """为当前线程获取/缓存 TinyShare 客户端，避免跨线程共享实例。"""
    client = getattr(_THREAD_LOCAL, "client", None)
    cached_token = getattr(_THREAD_LOCAL, "token", None)
    if client is None or cached_token != token:
        client = create_client(token)
        _THREAD_LOCAL.client = client
        _THREAD_LOCAL.token = token
    return client


def fetch_daily_data(client, code: str, start_date: str, end_date: str, logger: logging.Logger,
                     max_retries: int, retry_delay: float) -> pd.DataFrame:
    """调用 TinyShare 日线接口获取指定股票的行情数据，带重试。"""
    for attempt in range(1, max_retries + 1):
        try:
            logger.debug("正在拉取 %s [%s - %s]，第 %d 次尝试", code, start_date, end_date, attempt)
            df = client.hk_daily_ts(ts_code=code, start_date=start_date, end_date=end_date)
            return pd.DataFrame(df)
        except Exception as exc:
            logger.warning("请求 %s 失败 (%d/%d): %s", code, attempt, max_retries, exc)
            if attempt == max_retries:
                raise
            time.sleep(retry_delay)
    return pd.DataFrame()


def normalize_dataframe(df: pd.DataFrame, code: str, logger: logging.Logger) -> pd.DataFrame:
    """统一字段与索引格式，便于后续处理。"""
    if df is None or df.empty:
        logger.info("股票 %s 在指定区间内无返回数据。", code)
        return pd.DataFrame()

    df = df.copy()

    date_col = None
    for candidate in ("trade_date", "date", "trade_dt"):
        if candidate in df.columns:
            date_col = candidate
            break

    if not date_col:
        logger.error("股票 %s 缺少日期字段，返回列: %s", code, list(df.columns))
        return pd.DataFrame()

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)

    rename_map = {
        "open": "开盘",
        "open_price": "开盘",
        "high": "最高",
        "high_price": "最高",
        "low": "最低",
        "low_price": "最低",
        "close": "收盘",
        "close_price": "收盘",
        "volume": "成交量",
        "vol": "成交量",
        "turnover": "成交额",
        "amount": "成交额",
    }

    for source, target in rename_map.items():
        if source in df.columns and target not in df.columns:
            df.rename(columns={source: target}, inplace=True)

    df.set_index(date_col, inplace=True)

    numeric_cols = ["开盘", "最高", "最低", "收盘", "成交量", "成交额"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["ts_code"] = code
    df = df[~df.index.duplicated(keep="last")]

    return df


def merge_with_existing(code: str, new_data: pd.DataFrame, overwrite: bool,
                        logger: logging.Logger) -> tuple[pd.DataFrame, int]:
    """合并历史数据并返回新增行数，除非指定覆盖。"""
    processed_path = PROCESSED_DATA_DIR / f"{code.replace('.', '_')}_daily.pkl"

    if overwrite or not processed_path.exists():
        return new_data, len(new_data) if new_data is not None else 0

    try:
        existing = pd.read_pickle(processed_path)
    except Exception as exc:
        logger.warning("读取已有数据失败，将覆盖写入: %s (%s)", processed_path, exc)
        return new_data, len(new_data) if new_data is not None else 0

    if existing is None or existing.empty:
        return new_data, len(new_data) if new_data is not None else 0

    existing = existing.copy()
    combined = pd.concat([existing, new_data])
    combined = combined[~combined.index.duplicated(keep="last")]
    combined = combined.sort_index()
    if new_data is None or new_data.empty:
        return combined, 0

    new_rows = new_data.index.difference(existing.index)
    return combined, len(new_rows)


def save_results(code: str, raw_snapshot: pd.DataFrame, processed_df: pd.DataFrame,
                 logger: logging.Logger) -> None:
    """写入原始和处理后的数据。"""
    if not raw_snapshot.empty:
        raw_path = RAW_DATA_DIR / f"{code.replace('.', '_')}_daily_raw.csv"
        raw_snapshot.to_csv(raw_path, index=False, encoding="utf-8-sig")
        logger.info("原始数据已保存: %s (本次返回 %d 条)", raw_path, len(raw_snapshot))

    if not processed_df.empty:
        processed_path = PROCESSED_DATA_DIR / f"{code.replace('.', '_')}_daily.pkl"
        processed_df.to_pickle(processed_path)
        logger.info("处理后数据已保存: %s (共 %d 条记录)", processed_path, len(processed_df))
    else:
        logger.warning("股票 %s 处理后数据为空，未保存。", code)


def process_single_code(code: str, token: str, start_date: str, end_date: str, overwrite: bool,
                        max_retries: int, retry_delay: float, logger: logging.Logger) -> tuple[bool, int]:
    """并发任务：抓取并保存单只股票的数据。返回是否成功及新增记录数。"""
    try:
        client = get_thread_client(token)
        raw_df = fetch_daily_data(
            client=client,
            code=code,
            start_date=start_date,
            end_date=end_date,
            logger=logger,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        processed_snapshot = normalize_dataframe(raw_df, code, logger)
        merged_df, added_rows = merge_with_existing(code, processed_snapshot, overwrite, logger)
        save_results(code, raw_df, merged_df, logger)
        if added_rows:
            logger.info("股票 %s 本次新增 %d 条记录", code, added_rows)
        else:
            logger.info("股票 %s 无新增记录，可能是重复区间或数据缺失。", code)
        return True, added_rows
    except Exception as exc:
        logger.exception("更新股票 %s 失败: %s", code, exc)
        return False, 0


def record_last_run(codes: Iterable[str], start_date: str, end_date: str) -> None:
    """记录最新运行信息。"""
    ensure_directories()
    payload = {
        "last_run": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "codes": list(codes),
        "start_date": start_date,
        "end_date": end_date,
    }
    LAST_RUN_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """命令行参数解析。"""
    parser = argparse.ArgumentParser(description="TinyShare 港股日线行情更新脚本")
    parser.add_argument("--codes", nargs="+", help="直接在命令行指定股票代码列表，如 00001.HK 00700.HK")
    parser.add_argument("--code-file", help="包含股票代码的文本文件，每行一只股票")
    parser.add_argument("--limit", type=int, help="仅处理前 N 只股票（在合并代码后截取）")
    parser.add_argument("--start-date", help="起始日期 (YYYYMMDD)，默认取最近 30 个自然日")
    parser.add_argument("--end-date", help="结束日期 (YYYYMMDD)，默认今天")
    parser.add_argument("--token", help="TinyShare 访问 token，覆盖环境变量和本地文件")
    parser.add_argument("--overwrite", action="store_true", help="覆盖写入，不与历史数据合并")
    parser.add_argument("--max-retries", type=int, default=3, help="接口请求最大重试次数")
    parser.add_argument("--retry-delay", type=float, default=1.0, help="重试之间的等待秒数")
    parser.add_argument("--max-workers", type=int, default=8, help="并发线程数，默认 8")
    parser.add_argument("--log-level", default="INFO", help="日志级别 (DEBUG/INFO/WARNING/ERROR)")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logger = setup_logger(args.log_level)

    try:
        start_default = datetime.today() - timedelta(days=30)
        end_default = datetime.today()
        start_date = normalize_date(args.start_date, start_default)
        end_date = normalize_date(args.end_date, end_default)
        codes = resolve_codes(args.codes, args.code_file, args.limit, logger)
        token = load_token(args.token)
        _ = create_client(token)  # 预检 token 是否有效
    except Exception as exc:
        logger.error("初始化失败: %s", exc)
        return 1

    logger.info(
        "开始更新港股日线数据：共 %d 只，线程数 %d，时间范围 %s - %s",
        len(codes),
        args.max_workers,
        start_date,
        end_date,
    )

    success_count = 0
    failures: List[str] = []

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as executor:
        future_to_code = {
            executor.submit(
                process_single_code,
                code,
                token,
                start_date,
                end_date,
                args.overwrite,
                args.max_retries,
                args.retry_delay,
                logger,
            ): code
            for code in codes
        }

        for future in as_completed(future_to_code):
            code = future_to_code[future]
            try:
                success, _ = future.result()
            except Exception as exc:
                logger.exception("股票 %s 处理时出现未捕获异常: %s", code, exc)
                failures.append(code)
            else:
                if success:
                    success_count += 1
                else:
                    failures.append(code)

    record_last_run(codes, start_date, end_date)
    if failures:
        logger.warning("共有 %d 只股票更新失败: %s", len(failures), ", ".join(sorted(failures)))
    logger.info("港股日线数据更新完成。成功: %d，失败: %d", success_count, len(failures))
    return 0 if success_count else 2


if __name__ == "__main__":
    sys.exit(main())
