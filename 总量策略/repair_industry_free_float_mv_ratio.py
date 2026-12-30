import argparse
import logging
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import tushare as ts
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config.config import Config  # noqa: E402
from utils.market_indicators import MarketIndicators  # noqa: E402

TUSHARE_TOKEN_CANDIDATES = [
    os.path.join(os.path.dirname(BASE_DIR), ".tushare_token"),
    os.path.join(BASE_DIR, ".tushare_token"),
    os.path.join(os.path.dirname(BASE_DIR), "config", "tushare_token.txt"),
    os.path.expanduser("~/.tushare_token"),
]

DAILY_BASIC_FIELDS = [
    "ts_code",
    "trade_date",
    "float_share",
    "free_share",
    "circ_mv",
]


def setup_logger():
    log_dir = os.path.join(BASE_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"repair_free_float_ratio_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger(__name__)


def load_tushare_token():
    env_token = os.getenv("TUSHARE_TOKEN", "").strip()
    if env_token:
        return env_token
    for path in TUSHARE_TOKEN_CANDIDATES:
        if os.path.exists(path):
            token = open(path, "r", encoding="utf-8").read().strip()
            if token:
                return token
    raise RuntimeError("未找到 TuShare token，请设置环境变量 TUSHARE_TOKEN 或在项目根/.tushare_token 中配置。")


def init_tushare_client(logger):
    token = load_tushare_token()
    ts.set_token(token)
    try:
        return ts.pro_api(token)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"初始化 TuShare 客户端失败: {exc}")
        raise


def compute_ratio_from_daily_basic(batch_df: pd.DataFrame, industry_map: dict, all_industries: list[str]) -> pd.DataFrame:
    if batch_df is None or batch_df.empty:
        return pd.DataFrame(columns=["industry", "free_float_mv", "market_free_float_mv", "ratio"])

    df = batch_df.copy()
    df["stock_code"] = df["ts_code"].astype(str).str.split(".").str[0]
    df["industry"] = df["stock_code"].map(industry_map)
    df = df.dropna(subset=["industry"])
    if df.empty:
        return pd.DataFrame(columns=["industry", "free_float_mv", "market_free_float_mv", "ratio"])

    circ_mv = pd.to_numeric(df["circ_mv"], errors="coerce")
    float_share = pd.to_numeric(df["float_share"], errors="coerce")
    free_share = pd.to_numeric(df["free_share"], errors="coerce")
    valid = (float_share > 0) & free_share.notna() & circ_mv.notna()

    df = df.loc[valid].copy()
    if df.empty:
        return pd.DataFrame(columns=["industry", "free_float_mv", "market_free_float_mv", "ratio"])

    share_ratio = free_share.loc[valid] / float_share.loc[valid]
    df["free_float_mv"] = circ_mv.loc[valid] * share_ratio
    df["free_float_mv"] = df["free_float_mv"].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["free_float_mv"])
    if df.empty:
        return pd.DataFrame(columns=["industry", "free_float_mv", "market_free_float_mv", "ratio"])

    industry_sum = df.groupby("industry")["free_float_mv"].sum()
    market_total = float(industry_sum.sum())
    industry_sum = industry_sum.reindex(all_industries)

    ratio = industry_sum / market_total if market_total > 0 else pd.Series(np.nan, index=industry_sum.index)
    out = pd.DataFrame(
        {
            "industry": industry_sum.index,
            "free_float_mv": industry_sum.values,
            "market_free_float_mv": market_total,
            "ratio": ratio.values,
        }
    )
    return out


def rolling_percentile(values: np.ndarray, window: int) -> list[float]:
    from bisect import bisect_left, bisect_right, insort

    result = [np.nan] * len(values)
    sorted_window: list[float] = []
    for i, val in enumerate(values):
        if i >= window:
            old_val = values[i - window]
            if not np.isnan(old_val):
                idx = bisect_left(sorted_window, old_val)
                if idx < len(sorted_window) and sorted_window[idx] == old_val:
                    sorted_window.pop(idx)
        if np.isnan(val):
            result[i] = np.nan
            continue
        insort(sorted_window, val)
        if sorted_window:
            pos = bisect_right(sorted_window, val)
            result[i] = pos / len(sorted_window)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="修复行业自由流通市值占比/5年分位：复用历史大文件 + 补齐缺口日期 + 回写 market_structure。"
    )
    parser.add_argument("--start-date", help="仅修复该日期之后（含）的缺口，格式 YYYY-MM-DD，可选。")
    parser.add_argument("--sleep", type=float, default=0.25, help="按交易日拉 daily_basic 时的间隔秒数，默认 0.25。")
    parser.add_argument("--no-fetch", action="store_true", help="不从 TuShare 拉缺口日期，仅用本地已有数据回写。")
    args = parser.parse_args()

    logger = setup_logger()
    config = Config()
    data_dir = config.DATA_PATH
    mi = MarketIndicators(data_dir)

    market_structure_path = os.path.join(data_dir, "market_structure", "daily_market_structure.pkl")
    if not os.path.exists(market_structure_path):
        raise FileNotFoundError(f"找不到市场结构文件: {market_structure_path}")

    logger.info("加载市场结构: %s", market_structure_path)
    market_structure_df = pd.read_pickle(market_structure_path)
    if market_structure_df is None or market_structure_df.empty:
        raise RuntimeError("市场结构数据为空，无法修复")
    market_structure_df = market_structure_df.copy()
    market_structure_df["date"] = pd.to_datetime(market_structure_df["date"], errors="coerce")
    market_structure_df = market_structure_df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    if args.start_date:
        cutoff = pd.to_datetime(args.start_date)
        market_structure_df = market_structure_df[market_structure_df["date"] >= cutoff].copy()
        if market_structure_df.empty:
            logger.warning("start-date 过滤后无数据，退出。")
            return 0

    logger.info("加载历史自由流通占比大文件（自动选择更完整版本）...")
    base_ratio_df = mi.load_industry_free_float_mv_ratio(use_latest=True)
    if base_ratio_df is None or base_ratio_df.empty:
        raise RuntimeError("未找到历史行业自由流通占比数据（industry_free_float_mv_ratio_*.pkl）")
    base_ratio_df = base_ratio_df.copy()
    base_ratio_df["date"] = pd.to_datetime(base_ratio_df["date"], errors="coerce")
    base_ratio_df = base_ratio_df.dropna(subset=["date"])
    base_ratio_df = base_ratio_df.sort_values(["industry", "date"]).reset_index(drop=True)

    base_end_date = base_ratio_df["date"].max()
    ms_end_date = market_structure_df["date"].max()
    logger.info("历史占比覆盖至 %s；市场结构最新日期 %s", base_end_date.strftime("%Y-%m-%d"), ms_end_date.strftime("%Y-%m-%d"))

    # 行业映射
    industry_stocks_df = mi.load_industry_stocks()
    if industry_stocks_df is None or industry_stocks_df.empty:
        raise RuntimeError("未能加载行业映射 sw_industry_stocks.pkl")
    industry_map = dict(zip(industry_stocks_df["代码"], industry_stocks_df["行业"]))
    all_industries = sorted(base_ratio_df["industry"].dropna().unique().tolist())

    # 需要补齐的日期：market_structure 中晚于 base_end_date 的全部交易日
    extra_dates = sorted(d for d in market_structure_df["date"].unique() if d > base_end_date)
    logger.info("需要补齐的交易日数量: %d", len(extra_dates))
    if not extra_dates:
        logger.info("无需补齐，退出。")
        return 0

    if args.no_fetch:
        logger.warning("--no-fetch 已启用：将不会从 TuShare 补缺口日期。")
        return 0

    pro = init_tushare_client(logger)
    new_rows = []
    for dt in tqdm(extra_dates, desc="补齐 daily_basic -> 行业自由流通占比"):
        trade_date = dt.strftime("%Y%m%d")
        try:
            batch_df = pro.daily_basic(trade_date=trade_date, fields=",".join(DAILY_BASIC_FIELDS))
        except Exception as exc:  # noqa: BLE001
            logger.error("拉取 daily_basic 失败 %s: %s", trade_date, exc)
            continue
        if batch_df is None or batch_df.empty:
            logger.warning("daily_basic 为空: %s", trade_date)
            continue

        batch_df["trade_date"] = pd.to_datetime(batch_df["trade_date"], errors="coerce")
        ratio_by_ind = compute_ratio_from_daily_basic(batch_df, industry_map, all_industries)
        if ratio_by_ind.empty:
            logger.warning("无法从 daily_basic 计算行业自由流通占比: %s", trade_date)
            continue

        ratio_by_ind.insert(0, "date", dt)
        new_rows.append(ratio_by_ind)

        if args.sleep and args.sleep > 0:
            time.sleep(args.sleep)

    if not new_rows:
        raise RuntimeError("未成功补齐任何日期，请检查 TuShare token/接口权限/网络")

    new_ratio_df = pd.concat(new_rows, ignore_index=True)
    new_ratio_df["ratio"] = pd.to_numeric(new_ratio_df["ratio"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    new_ratio_df["free_float_mv"] = pd.to_numeric(new_ratio_df["free_float_mv"], errors="coerce").replace([np.inf, -np.inf], np.nan)

    combined_df = pd.concat([base_ratio_df, new_ratio_df], ignore_index=True)
    combined_df["date"] = pd.to_datetime(combined_df["date"], errors="coerce")
    combined_df = combined_df.dropna(subset=["date", "industry"]).copy()
    combined_df = (
        combined_df.sort_values(["industry", "date"])
        .drop_duplicates(subset=["industry", "date"], keep="last")
        .reset_index(drop=True)
    )

    # 重算分位（全量，保证与历史口径一致）
    logger.info("重算 ratio_pctile_5y（滚动窗口=%d）...", 1260)
    pctiles = []
    for _, group in combined_df.groupby("industry", sort=False):
        values = group["ratio"].to_numpy()
        pctiles.extend(rolling_percentile(values, 1260))
    combined_df["ratio_pctile_5y"] = pctiles

    # 保存指标文件
    mi.save_industry_free_float_mv_ratio(combined_df)

    # 回写 market_structure 两列（dict）
    logger.info("回写 market_structure 两列（ratio / pctile）...")
    ratio_dict = {}
    pctile_dict = {}
    for date, group in combined_df.groupby("date"):
        date_str = date.strftime("%Y-%m-%d") if isinstance(date, pd.Timestamp) else str(date)
        ratio_dict[date_str] = dict(zip(group["industry"], group["ratio"]))
        pctile_dict[date_str] = dict(zip(group["industry"], group["ratio_pctile_5y"]))

    # 加载全量 market_structure 再回写（避免 start-date 过滤导致丢行）
    full_market_structure_df = pd.read_pickle(market_structure_path)
    full_market_structure_df = full_market_structure_df.copy()
    full_market_structure_df["date"] = pd.to_datetime(full_market_structure_df["date"], errors="coerce")
    full_market_structure_df = full_market_structure_df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    date_series = full_market_structure_df["date"].dt.strftime("%Y-%m-%d")

    mapped_ratio = date_series.map(ratio_dict)
    full_market_structure_df["industry_free_float_mv_ratio"] = mapped_ratio.apply(lambda x: x if isinstance(x, dict) else {})
    mapped_pctile = date_series.map(pctile_dict)
    full_market_structure_df["industry_free_float_mv_pctile_5y"] = mapped_pctile.apply(lambda x: x if isinstance(x, dict) else {})

    # 备份 + 保存
    backup_dir = os.path.dirname(market_structure_path)
    backup_name = f"daily_market_structure_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
    backup_path = os.path.join(backup_dir, backup_name)
    try:
        os.replace(market_structure_path, backup_path)
        logger.info("已备份原 market_structure 到: %s", backup_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("备份原 market_structure 失败（将直接覆盖）: %s", exc)

    full_market_structure_df.to_pickle(market_structure_path)
    logger.info("修复完成：已写回 %s", market_structure_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

