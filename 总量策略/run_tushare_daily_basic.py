import os
import sys
import argparse
import logging
from datetime import datetime
from typing import List

import pandas as pd
import tushare as ts
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config.config import Config  # noqa: E402
from utils.data_loader import DataLoader  # noqa: E402
from utils.data_processor import DataProcessor  # noqa: E402

# TuShare token 默认候选路径（与 update_stock_data.py 保持一致）
TUSHARE_TOKEN_CANDIDATES = [
    os.path.join(os.path.dirname(BASE_DIR), ".tushare_token"),
    os.path.join(BASE_DIR, ".tushare_token"),
    os.path.join(os.path.dirname(BASE_DIR), "config", "tushare_token.txt"),
    os.path.expanduser("~/.tushare_token"),
]

# TuShare daily_basic 字段集合
DAILY_BASIC_FIELDS = [
    "ts_code",
    "trade_date",
    "close",
    "turnover_rate",
    "turnover_rate_f",
    "volume_ratio",
    "pe",
    "pe_ttm",
    "pb",
    "ps",
    "ps_ttm",
    "dv_ratio",
    "dv_ttm",
    "total_share",
    "float_share",
    "free_share",
    "total_mv",
    "circ_mv",
]


def setup_logger():
    """创建文件+控制台双输出的日志器。"""
    log_dir = os.path.join(BASE_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"daily_basic_{datetime.now().strftime('%Y%m%d')}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


def load_tushare_token():
    """读取 TuShare token，优先环境变量，其次常见路径。"""
    env_token = os.getenv("TUSHARE_TOKEN", "").strip()
    if env_token:
        return env_token

    for path in TUSHARE_TOKEN_CANDIDATES:
        if os.path.exists(path):
            candidate = open(path, "r", encoding="utf-8").read().strip()
            if candidate:
                return candidate

    raise RuntimeError("未找到 TuShare token，请设置环境变量 TUSHARE_TOKEN 或在项目根/.tushare_token 中配置。")


def init_tushare_client(logger):
    token = load_tushare_token()
    ts.set_token(token)
    try:
        pro = ts.pro_api(token)
        return pro
    except Exception as e:  # noqa: BLE001
        logger.error(f"初始化 TuShare 客户端失败: {e}")
        raise


def to_ts_code(code: str) -> str:
    code = str(code).strip()
    if "." in code:
        return code
    suffix = "SH" if code.startswith("6") else "SZ"
    return f"{code}.{suffix}"


def fetch_daily_basic(pro, ts_code: str, start_date: str, end_date: str, logger):
    """调用 TuShare daily_basic，返回 DataFrame。"""
    try:
        df = pro.daily_basic(
            ts_code=ts_code,
            start_date=start_date,
            end_date=end_date,
            fields=",".join(DAILY_BASIC_FIELDS),
        )
        if df is None or df.empty:
            return pd.DataFrame(columns=DAILY_BASIC_FIELDS)

        df = df.drop_duplicates(subset=["trade_date"], keep="last")
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values("trade_date")
        return df
    except Exception as e:  # noqa: BLE001
        logger.error(f"获取 {ts_code} daily_basic 失败: {e}")
        return pd.DataFrame(columns=DAILY_BASIC_FIELDS)


def fetch_daily_basic_by_date(pro, trade_date: str, logger) -> pd.DataFrame:
    """调用 TuShare daily_basic，按交易日一次拉取全市场数据。"""
    try:
        df = pro.daily_basic(trade_date=trade_date, fields=",".join(DAILY_BASIC_FIELDS))
        if df is None or df.empty:
            return pd.DataFrame(columns=DAILY_BASIC_FIELDS)

        df = df.drop_duplicates(subset=["ts_code"], keep="last")
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df["stock_code"] = df["ts_code"].apply(lambda x: str(x).split(".")[0])
        return df
    except Exception as e:  # noqa: BLE001
        logger.error(f"按交易日获取 daily_basic 失败: {e}")
        return pd.DataFrame(columns=DAILY_BASIC_FIELDS)


def merge_daily_basic_into_stock(
    stock_code,
    processed_dir,
    pro,
    data_processor,
    logger,
    start_date=None,
    end_date=None,
):
    """
    将 TuShare daily_basic 字段按日期追加到现有 PKL，不改动已有指标/价格列。
    只填充新列或原列中的空值，不覆盖已有有效值。
    """
    pkl_path = os.path.join(processed_dir, f"{stock_code}_daily.pkl")
    if not os.path.exists(pkl_path):
        logger.warning(f"股票 {stock_code} 本地 PKL 不存在，跳过 daily_basic 合并")
        return False

    try:
        existing_df = pd.read_pickle(pkl_path)
    except Exception as e:  # noqa: BLE001
        logger.error(f"读取 {stock_code} PKL 失败: {e}")
        return False

    if existing_df is None or existing_df.empty:
        logger.warning(f"股票 {stock_code} 本地 PKL 为空，跳过 daily_basic 合并")
        return False

    if not isinstance(existing_df.index, pd.DatetimeIndex):
        existing_df.index = pd.to_datetime(existing_df.index, errors="coerce")
        existing_df = existing_df[~existing_df.index.isna()]
        if existing_df.empty:
            logger.warning(f"股票 {stock_code} PKL 转换日期后为空，跳过 daily_basic 合并")
            return False

    existing_df = existing_df.sort_index()
    start_dt = existing_df.index.min()
    start_str = start_date or start_dt.strftime("%Y%m%d")
    end_str = end_date or datetime.now().strftime("%Y%m%d")

    ts_code = to_ts_code(stock_code)
    basic_df = fetch_daily_basic(pro, ts_code, start_str, end_str, logger)
    if basic_df.empty:
        logger.warning(f"股票 {stock_code} daily_basic 拉取为空，跳过")
        return False

    aligned_basic = basic_df.set_index("trade_date")
    aligned_basic = aligned_basic.reindex(existing_df.index)

    merged = existing_df.copy()
    for col in aligned_basic.columns:
        if col == "ts_code":
            continue
        if col in merged.columns:
            merged[col] = merged[col].combine_first(aligned_basic[col])
        else:
            merged[col] = aligned_basic[col]

    try:
        data_processor.save_stock_data(stock_code, merged)
        return True
    except Exception as e:  # noqa: BLE001
        logger.error(f"保存 {stock_code} daily_basic 合并结果失败: {e}")
        return False


def update_daily_basic_for_all(config, logger, start_date=None, end_date=None, stocks=None):
    """获取并合并 daily_basic 全量字段到本地 PKL，不影响已有指标。"""
    return update_daily_basic_for_all_with_workers(config, logger, start_date, end_date, stocks, workers=1)


def update_daily_basic_for_all_with_workers(
    config, logger, start_date=None, end_date=None, stocks=None, workers=1
):
    processed_dir = os.path.join(config.DATA_PATH, "processed")
    if not os.path.exists(processed_dir):
        logger.error("processed 目录不存在，无法合并 daily_basic")
        return 0, []

    data_processor = DataProcessor(config.DATA_PATH)
    try:
        pro = init_tushare_client(logger)
    except Exception:
        return 0, []

    if stocks:
        target_codes = stocks
    else:
        target_codes = [f.replace("_daily.pkl", "") for f in os.listdir(processed_dir) if f.endswith("_daily.pkl")]

    if not target_codes:
        logger.error("未找到需要处理的股票代码")
        return 0, []

    success = 0
    failed = []
    logger.info(f"开始为 {len(target_codes)} 只股票合并 daily_basic 全量字段")

    def _worker(code):
        ok = merge_daily_basic_into_stock(code, processed_dir, pro, data_processor, logger, start_date, end_date)
        return code, ok

    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_worker, code): code for code in target_codes}
            for fut in tqdm(as_completed(futures), total=len(target_codes), desc="合并 daily_basic"):
                code, ok = fut.result()
                if ok:
                    success += 1
                else:
                    failed.append(code)
    else:
        for code in tqdm(target_codes, desc="合并 daily_basic"):
            code, ok = _worker(code)
            if ok:
                success += 1
            else:
                failed.append(code)

    if failed:
        logger.warning(f"daily_basic 合并失败 {len(failed)} 只，示例: {failed[:5]}")
    logger.info(f"daily_basic 合并完成：成功 {success} / {len(target_codes)}")
    return success, failed


def update_daily_basic_by_date(config, logger, trade_date: str, stocks=None):
    """
    按单个交易日批量获取 daily_basic，并为本地 PKL 填充该日字段。
    仅填充缺失值，不覆盖已有数据。
    """
    return update_daily_basic_by_date_with_workers(config, logger, trade_date, stocks, workers=1)


def update_daily_basic_by_date_with_workers(config, logger, trade_date: str, stocks=None, workers=1):
    processed_dir = os.path.join(config.DATA_PATH, "processed")
    if not os.path.exists(processed_dir):
        logger.error("processed 目录不存在，无法合并 daily_basic")
        return 0, []

    data_processor = DataProcessor(config.DATA_PATH)
    try:
        pro = init_tushare_client(logger)
    except Exception:
        return 0, []

    batch_df = fetch_daily_basic_by_date(pro, trade_date, logger)
    if batch_df.empty:
        logger.error(f"{trade_date} daily_basic 获取为空")
        return 0, []

    trade_dt = pd.to_datetime(trade_date)
    basic_cols = [c for c in DAILY_BASIC_FIELDS if c not in ("ts_code", "trade_date")]
    df_by_code = batch_df.set_index("stock_code")

    if stocks:
        target_codes = stocks
    else:
        target_codes = [f.replace("_daily.pkl", "") for f in os.listdir(processed_dir) if f.endswith("_daily.pkl")]

    if not target_codes:
        logger.error("未找到需要处理的股票代码")
        return 0, []

    success = 0
    failed = []
    logger.info(f"开始批量合并 {trade_date} daily_basic，共 {len(target_codes)} 只股票")

    def _worker(code):
        if code not in df_by_code.index:
            logger.warning(f"{trade_date} 无 {code} 的 daily_basic 数据，跳过")
            return code, False, True  # skipped

        row = df_by_code.loc[code]
        row_df = pd.DataFrame([row[basic_cols]], index=[trade_dt])

        pkl_path = os.path.join(processed_dir, f"{code}_daily.pkl")
        if not os.path.exists(pkl_path):
            logger.warning(f"股票 {code} 本地 PKL 不存在，跳过 daily_basic 合并")
            return code, False, True

        try:
            existing_df = pd.read_pickle(pkl_path)
        except Exception as e:  # noqa: BLE001
            logger.error(f"读取 {code} PKL 失败: {e}")
            return code, False, False

        if existing_df is None or existing_df.empty:
            logger.warning(f"股票 {code} 本地 PKL 为空，跳过 daily_basic 合并")
            return code, False, True

        if not isinstance(existing_df.index, pd.DatetimeIndex):
            existing_df.index = pd.to_datetime(existing_df.index, errors="coerce")
            existing_df = existing_df[~existing_df.index.isna()]
            if existing_df.empty:
                logger.warning(f"股票 {code} PKL 转换日期后为空，跳过 daily_basic 合并")
                return code, False, True

        existing_df = existing_df.reindex(existing_df.index.union([trade_dt])).sort_index()
        merged = existing_df.combine_first(row_df)

        try:
            data_processor.save_stock_data(code, merged)
            return code, True, False
        except Exception as e:  # noqa: BLE001
            logger.error(f"保存 {code} daily_basic 合并结果失败: {e}")
            return code, False, False

    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_worker, code): code for code in target_codes}
            for fut in tqdm(as_completed(futures), total=len(target_codes), desc="批量合并 daily_basic"):
                code, ok, skipped = fut.result()
                if skipped:
                    continue
                if ok:
                    success += 1
                else:
                    failed.append(code)
    else:
        for code in tqdm(target_codes, desc="批量合并 daily_basic"):
            code, ok, skipped = _worker(code)
            if skipped:
                continue
            if ok:
                success += 1
            else:
                failed.append(code)

    if failed:
        logger.warning(f"{trade_date} daily_basic 合并失败 {len(failed)} 只，示例: {failed[:5]}")
    logger.info(f"{trade_date} daily_basic 合并完成：成功 {success} / {len(target_codes)}")
    return success, failed


def _normalize_trade_date(trade_date):
    """接受 datetime/pd.Timestamp/字符串，统一返回 YYYYMMDD 字符串。"""
    if trade_date is None:
        return None
    if isinstance(trade_date, str):
        return trade_date.replace("-", "").strip()
    try:
        return trade_date.strftime("%Y%m%d")
    except Exception:
        return None


def _collect_trading_dates(data_loader, start_str: str, end_str: str, logger) -> List[str]:
    """获取 start~end 之间的交易日列表（含端点），优先使用交易日历。"""
    start_dt = pd.to_datetime(start_str)
    end_dt = pd.to_datetime(end_str)

    dates = data_loader.get_trading_dates()
    if dates:
        dates = [d for d in dates if isinstance(d, (datetime, pd.Timestamp)) and start_dt <= d <= end_dt]
        dates = sorted(set(dates))
        if dates:
            return [d.strftime("%Y%m%d") for d in dates]

    # 回退：用工作日序列
    logger.warning("交易日历不可用，使用工作日序列作为近似")
    bdays = pd.date_range(start=start_dt, end=end_dt, freq="B")
    return [d.strftime("%Y%m%d") for d in bdays]


def main():
    parser = argparse.ArgumentParser(
        description="拉取并合并 TuShare daily_basic 字段，写入 processed PKL（独立脚本）。"
    )
    parser.add_argument(
        "--trade-date",
        help="单日模式下的交易日，格式 YYYYMMDD，默认自动取最近有效交易日。",
    )
    parser.add_argument(
        "--start-date",
        help="区间模式的开始日期 YYYYMMDD（指定后进入区间模式，需要配合 --end-date 可选）。",
    )
    parser.add_argument(
        "--end-date",
        help="区间模式的结束日期 YYYYMMDD（未指定时默认用当前日期）。",
    )
    parser.add_argument(
        "--stocks",
        nargs="+",
        help="指定股票代码列表，只处理这些股票；默认处理 processed 目录下的全部股票。",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "by-date", "range"],
        default="auto",
        help="auto：有 start/end 则区间，否则单日；by-date：强制单日；range：强制区间。",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="并发线程数（写入/合并），默认 8；设为 1 则串行。",
    )
    args = parser.parse_args()

    logger = setup_logger()
    config = Config()
    data_loader = DataLoader(config, logger=logger)

    # 确定模式
    mode = args.mode
    if mode == "auto":
        mode = "range" if args.start_date or args.end_date else "by-date"

    logger.info(f"DATA_PATH = {config.DATA_PATH}")
    os.makedirs(os.path.join(config.DATA_PATH, "processed"), exist_ok=True)
    workers = max(1, args.workers)

    if mode == "by-date":
        trade_date_str = args.trade_date
        if not trade_date_str:
            latest_trading = data_loader.get_last_valid_trading_date()
            trade_date_str = _normalize_trade_date(latest_trading)
        else:
            trade_date_str = _normalize_trade_date(trade_date_str)

        if not trade_date_str:
            logger.error("无法确定交易日，退出。")
            return 1

        logger.info(f"单日模式：准备合并 {trade_date_str} daily_basic")
        success, failed = update_daily_basic_by_date_with_workers(
            config, logger, trade_date_str, stocks=args.stocks, workers=workers
        )
        logger.info(f"完成：成功 {success}，失败 {len(failed)}")
        return 0 if success > 0 and not failed else 1

    # range 模式
    start_date = _normalize_trade_date(args.start_date)
    if not start_date:
        logger.error("区间模式需要指定 --start-date（YYYYMMDD）")
        return 1
    end_date = _normalize_trade_date(args.end_date) or datetime.now().strftime("%Y%m%d")

    dates = _collect_trading_dates(data_loader, start_date, end_date, logger)
    if not dates:
        logger.error("未获取到交易日列表，退出。")
        return 1

    logger.info(f"区间模式：共 {len(dates)} 个交易日，准备按日批量拉取并合并 daily_basic")
    total_success = 0
    total_failed: List[str] = []

    for idx, trade_date in enumerate(dates, 1):
        logger.info(f"[{idx}/{len(dates)}] 处理交易日 {trade_date}")
        success, failed = update_daily_basic_by_date_with_workers(
            config, logger, trade_date, stocks=args.stocks, workers=workers
        )
        total_success += success
        total_failed.extend(failed)

    logger.info(f"区间处理完成：累计成功 {total_success}，失败 {len(total_failed)}")
    if total_failed:
        logger.warning(f"失败示例: {total_failed[:5]}")
    return 0 if total_success > 0 and not total_failed else 1


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except KeyboardInterrupt:
        print("\n用户中断")
        sys.exit(1)
