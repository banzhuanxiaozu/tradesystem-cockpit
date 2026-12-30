import argparse
import json
import logging
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, asdict
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = PROJECT_ROOT / "data" / "market_data" / "daily" / "daily_qfq.parquet"
PROCESSED_DIR = PROJECT_ROOT / "总量策略" / "data" / "processed"
RUN_SPLIT_SCRIPT = PROJECT_ROOT / "总量策略" / "run_tushare_split_daily.py"
UPDATE_STOCK_SCRIPT = PROJECT_ROOT / "总量策略" / "update_stock_data.py"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "总量策略" / "logs" / "daily_data_check_report.json"


@dataclass
class IssueDetail:
    missing_count: int = 0
    missing_examples: List[str] = None
    extra_count: int = 0
    extra_examples: List[str] = None
    has_duplicates: bool = False
    not_monotonic: bool = False
    non_datetime_index: bool = False
    empty_file: bool = False
    file_missing: bool = False
    baseline_missing: bool = False
    latest_processed_date: Optional[str] = None
    earliest_processed_date: Optional[str] = None

    def to_dict(self) -> Dict:
        data = asdict(self)
        # ensure lists default to []
        if data["missing_examples"] is None:
            data["missing_examples"] = []
        if data["extra_examples"] is None:
            data["extra_examples"] = []
        return data


def chunked(seq: Sequence[str], size: int) -> Iterable[List[str]]:
    """Yield successive chunk-sized lists from seq."""
    if size <= 0:
        size = len(seq)
    iterator = iter(seq)
    while True:
        rows = list(islice(iterator, size))
        if not rows:
            break
        yield rows


def ensure_parquet_available(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"找不到 parquet 数据文件：{path}")


def load_baseline_dates(path: Path) -> Tuple[Dict[str, pd.DatetimeIndex], Dict[str, str]]:
    logging.info("读取全市场基准数据：%s", path)
    df = pd.read_parquet(path, columns=["ts_code", "trade_date"])
    if df.empty:
        raise RuntimeError("parquet 日线数据为空，无法执行对比。")
    if not pd.api.types.is_datetime64_any_dtype(df["trade_date"]):
        df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["trade_date", "ts_code"])
    grouped: Dict[str, pd.DatetimeIndex] = {}
    code_lookup: Dict[str, str] = {}
    for ts_code, group in df.groupby("ts_code"):
        dates = pd.DatetimeIndex(group["trade_date"].sort_values().unique(), name="trade_date")
        if len(dates) == 0:
            continue
        grouped[ts_code] = dates
        base = ts_code.split(".")[0]
        code_lookup[base] = ts_code
    logging.info("基准数据覆盖股票数：%d", len(grouped))
    return grouped, code_lookup


def analyze_processed_files(
    processed_dir: Path,
    baseline: Dict[str, pd.DatetimeIndex],
    code_lookup: Dict[str, str],
) -> Tuple[Dict[str, IssueDetail], Set[str], Dict[str, int]]:
    issues: Dict[str, IssueDetail] = {}
    rebuild_targets: Set[str] = set()
    stats_counter = Counter()

    processed_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(processed_dir.glob("*_daily.pkl"))
    total_files = len(files)
    logging.info("检测单股文件数量：%d", total_files)

    iterator: Iterable[Path]
    if tqdm is not None:
        iterator = tqdm(files, desc="扫描个股数据", unit="stock")
    else:
        iterator = files

    for file_path in iterator:
        stock_code = file_path.stem.replace("_daily", "")
        detail = IssueDetail()
        baseline_key = code_lookup.get(stock_code)
        baseline_dates = baseline.get(baseline_key) if baseline_key else None
        try:
            df = pd.read_pickle(file_path)
        except Exception as exc:  # noqa: BLE001
            logging.warning("读取 %s 失败：%s，标记为重建。", file_path.name, exc)
            detail.empty_file = True
            rebuild_targets.add(stock_code)
            issues[stock_code] = detail
            stats_counter["read_fail"] += 1
            continue

        if df.empty:
            detail.empty_file = True
            rebuild_targets.add(stock_code)
            issues[stock_code] = detail
            stats_counter["empty"] += 1
            continue

        index = df.index
        if not isinstance(index, pd.DatetimeIndex):
            detail.non_datetime_index = True
            rebuild_targets.add(stock_code)
            logging.debug("%s 索引不是 DatetimeIndex。", stock_code)
            try:
                index = pd.to_datetime(index, errors="coerce")
            except Exception:  # noqa: BLE001
                index = pd.DatetimeIndex([], name="trade_date")
        else:
            if index.tz:
                index = index.tz_convert(None)

        if index.hasnans:
            detail.non_datetime_index = True
            rebuild_targets.add(stock_code)
            index = index.dropna()

        if len(index) == 0:
            detail.empty_file = True
            rebuild_targets.add(stock_code)
            issues[stock_code] = detail
            stats_counter["empty"] += 1
            continue

        # ensure sorted unique index copy for analysis
        sorted_index = pd.DatetimeIndex(index.unique()).sort_values()

        if len(sorted_index) != len(index) or index.has_duplicates:
            detail.has_duplicates = True
            rebuild_targets.add(stock_code)

        if not sorted_index.equals(index) and not index.is_monotonic_increasing:
            detail.not_monotonic = True
            rebuild_targets.add(stock_code)

        detail.latest_processed_date = sorted_index.max().strftime("%Y-%m-%d")
        detail.earliest_processed_date = sorted_index.min().strftime("%Y-%m-%d")

        if baseline_dates is None:
            detail.baseline_missing = True
            stats_counter["baseline_missing"] += 1
            issues[stock_code] = detail
            continue

        missing_dates = baseline_dates.difference(sorted_index)
        extra_dates = sorted_index.difference(baseline_dates)

        if len(missing_dates) > 0:
            detail.missing_count = int(len(missing_dates))
            detail.missing_examples = [d.strftime("%Y-%m-%d") for d in missing_dates[:10]]
            rebuild_targets.add(stock_code)
            stats_counter["missing"] += 1

        if len(extra_dates) > 0:
            detail.extra_count = int(len(extra_dates))
            detail.extra_examples = [d.strftime("%Y-%m-%d") for d in extra_dates[:10]]
            rebuild_targets.add(stock_code)
            stats_counter["extra"] += 1

        if any(
            [
                detail.missing_count,
                detail.extra_count,
                detail.has_duplicates,
                detail.not_monotonic,
                detail.non_datetime_index,
            ]
        ):
            issues[stock_code] = detail

    # find codes present in baseline but missing file entirely
    baseline_iter: Iterable[Tuple[str, pd.DatetimeIndex]]
    if tqdm is not None:
        baseline_iter = tqdm(
            baseline.items(),
            desc="基准缺失检查",
            total=len(baseline),
            unit="stock",
            leave=False,
        )
    else:
        baseline_iter = baseline.items()

    for ts_code, dates in baseline_iter:
        code_key = ts_code.split(".")[0]
        file_path = processed_dir / f"{code_key}_daily.pkl"
        if not file_path.exists():
            detail = IssueDetail(file_missing=True)
            detail.missing_count = len(dates)
            detail.missing_examples = [d.strftime("%Y-%m-%d") for d in dates[:10]]
            detail.baseline_missing = False
            issues[code_key] = detail
            rebuild_targets.add(code_key)
            stats_counter["file_missing"] += 1

    summary = {
        "total_processed_files": len(files),
        "issues_detected": len(issues),
        "rebuild_targets": len(rebuild_targets),
        "stats_breakdown": dict(stats_counter),
    }
    return issues, rebuild_targets, summary


def run_subprocess(command: List[str], cwd: Path, env: Optional[Dict[str, str]] = None) -> None:
    logging.info("执行命令：%s", " ".join(command))
    subprocess.run(command, check=True, cwd=str(cwd), env=env)


def rebuild_stocks(
    codes: Sequence[str],
    chunk_size: int,
    code_lookup: Dict[str, str],
    workers: Optional[int] = None,
) -> None:
    if not codes:
        return
    env = os.environ.copy()
    for chunk in chunked(list(codes), chunk_size):
        ts_codes = [code_lookup.get(code, code) for code in chunk]
        cmd = [
            sys.executable,
            str(RUN_SPLIT_SCRIPT),
            "--force-rewrite",
            "--codes",
            *ts_codes,
        ]
        if workers:
            cmd.extend(["--workers", str(workers)])
        run_subprocess(cmd, cwd=PROJECT_ROOT, env=env)


def post_update_stocks(
    codes: Sequence[str],
    chunk_size: int,
    code_lookup: Dict[str, str],
    verbose: bool = False,
) -> None:
    if not codes:
        return
    env = os.environ.copy()
    for chunk in chunked(list(codes), chunk_size):
        ts_codes = [code_lookup.get(code, code) for code in chunk]
        cmd = [
            sys.executable,
            str(UPDATE_STOCK_SCRIPT),
            "--mode",
            "update",
            "--stocks",
            *ts_codes,
        ]
        if verbose:
            cmd.append("--verbose")
        run_subprocess(cmd, cwd=PROJECT_ROOT, env=env)


def write_report(
    path: Path,
    *,
    summary_before: Dict,
    summary_after: Dict,
    issues_before: Dict[str, IssueDetail],
    issues_after: Dict[str, IssueDetail],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary_before": summary_before,
        "summary_after": summary_after,
        "issues_before": {code: detail.to_dict() for code, detail in issues_before.items()},
        "issues_after": {code: detail.to_dict() for code, detail in issues_after.items()},
    }
    path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("报告已写入：%s", path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查并修复单股日线数据与基准市场数据的差异。")
    parser.add_argument("--check-only", action="store_true", help="只做检测不执行修复。")
    parser.add_argument("--skip-post-update", action="store_true", help="修复后跳过 update_stock_data 补充。")
    parser.add_argument("--chunk-size", type=int, default=50, help="批量重建/更新的股票数量。")
    parser.add_argument("--workers", type=int, help="运行 run_tushare_split_daily.py 时的线程数覆盖。")
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH, help="报告输出路径。")
    parser.add_argument("--verbose", action="store_true", help="输出调试日志。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    ensure_parquet_available(PARQUET_PATH)
    baseline, code_lookup = load_baseline_dates(PARQUET_PATH)

    issues_before, rebuild_targets, summary_before = analyze_processed_files(PROCESSED_DIR, baseline, code_lookup)

    logging.info("初次检测发现问题股票数：%d", len(issues_before))
    if rebuild_targets:
        logging.info("需要修复的股票数：%d", len(rebuild_targets))
    else:
        logging.info("未检测到需要修复的股票。")

    if not args.check_only and rebuild_targets:
        logging.info("开始执行自动修复...")
        try:
            rebuild_stocks(sorted(rebuild_targets), args.chunk_size, code_lookup, args.workers)
        except subprocess.CalledProcessError as exc:
            logging.error("run_tushare_split_daily.py 执行失败：%s", exc)
            raise

        if not args.skip_post_update:
            logging.info("开始执行 update_stock_data 补充流程...")
            try:
                post_update_stocks(
                    sorted(rebuild_targets),
                    max(1, args.chunk_size // 2),
                    code_lookup,
                    verbose=args.verbose,
                )
            except subprocess.CalledProcessError as exc:
                logging.warning("update_stock_data 执行失败：%s", exc)

    # 复检
    issues_after, _, summary_after = analyze_processed_files(PROCESSED_DIR, baseline, code_lookup)

    logging.info("复检剩余问题股票数：%d", len(issues_after))
    newly_fixed = set(issues_before) - set(issues_after)
    if newly_fixed:
        logging.info("修复完成股票数：%d", len(newly_fixed))
    remaining = set(issues_after)
    if remaining:
        logging.warning("仍存在问题的股票：%d", len(remaining))

    write_report(
        args.report_path,
        summary_before=summary_before,
        summary_after=summary_after,
        issues_before=issues_before,
        issues_after=issues_after,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        logging.exception("执行过程中发生错误：%s", exc)
        sys.exit(1)
