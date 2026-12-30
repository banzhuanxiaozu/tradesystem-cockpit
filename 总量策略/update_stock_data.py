#!/usr/bin/env python
# coding: utf-8
import os
import sys
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from tqdm import tqdm
import logging
import concurrent.futures
from functools import partial, lru_cache
import json
import argparse
import pyarrow as pa
import pyarrow.feather as feather
import time
import akshare as ak # 添加 akshare 导入
import tushare as ts
from pathlib import Path
from tushare.market_data import TushareDataManager, TushareSettings


# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from config.config import Config
from utils.data_loader import DataLoader
from utils.data_processor import DataProcessor

# 时间戳文件路径
TIMESTAMP_FILE = os.path.join(BASE_DIR, 'logs', 'last_run_timestamp.json')

# Tushare token 默认候选路径
TUSHARE_TOKEN_CANDIDATES = [
    os.path.join(os.path.dirname(BASE_DIR), ".tushare_token"),
    os.path.join(BASE_DIR, ".tushare_token"),
    os.path.join(os.path.dirname(BASE_DIR), "config", "tushare_token.txt"),
    os.path.expanduser("~/.tushare_token"),
]

# 加载 Tushare token
def load_tushare_token():
    """读取 Tushare token，优先环境变量，其次常见路径"""
    env_token = os.getenv("TUSHARE_TOKEN", "").strip()
    if env_token:
        return env_token

    for path in TUSHARE_TOKEN_CANDIDATES:
        if os.path.exists(path):
            candidate = open(path, "r", encoding="utf-8").read().strip()
            if candidate:
                return candidate

    raise RuntimeError("未找到 Tushare token，请设置环境变量 TUSHARE_TOKEN 或在项目根目录/.tushare_token 中配置。")

# 初始化 Tushare 客户端
def init_tushare_client(logger):
    token = load_tushare_token()
    ts.set_token(token)
    try:
        pro = ts.pro_api(token)
        return pro
    except Exception as e:
        logger.error(f"初始化 Tushare 客户端失败: {e}")
        raise

# 股票代码转 ts_code
def to_ts_code(code: str) -> str:
    code = str(code).strip()
    if "." in code:
        return code
    # 简单双市场判断：6 开头为上交，其余深交
    suffix = "SH" if code.startswith("6") else "SZ"
    return f"{code}.{suffix}"

# ts_code -> 六位代码
def ts_code_to_stock_code(ts_code: str) -> str:
    return str(ts_code).split(".")[0]


def _pick_price_column(df: pd.DataFrame, base: str) -> pd.Series:
    """优先返回前复权列，否则返回原始列。"""
    qfq_col = f"{base}_qfq"
    if qfq_col in df.columns:
        return df[qfq_col]
    if base in df.columns:
        return df[base]
    return pd.Series([np.nan] * len(df), index=df.index)

# TuShare daily_basic 字段集合
DAILY_BASIC_FIELDS = [
    "ts_code", "trade_date", "close", "turnover_rate", "turnover_rate_f",
    "volume_ratio", "pe", "pe_ttm", "pb", "ps", "ps_ttm", "dv_ratio",
    "dv_ttm", "total_share", "float_share", "free_share", "total_mv", "circ_mv",
]

# 获取 daily_basic 数据（单只股票）
def fetch_daily_basic(pro, ts_code: str, start_date: str, end_date: str, logger):
    """调用 Tushare daily_basic，返回 DataFrame"""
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
    except Exception as e:
        logger.error(f"获取 {ts_code} daily_basic 失败: {e}")
        return pd.DataFrame(columns=DAILY_BASIC_FIELDS)

# 获取 daily_basic 数据（单个交易日批量）
def fetch_daily_basic_by_date(pro, trade_date: str, logger) -> pd.DataFrame:
    """调用 Tushare daily_basic，按交易日一次拉取全市场数据。"""
    try:
        df = pro.daily_basic(
            trade_date=trade_date,
            fields=",".join(DAILY_BASIC_FIELDS),
        )
        if df is None or df.empty:
            return pd.DataFrame(columns=DAILY_BASIC_FIELDS)

        df = df.drop_duplicates(subset=["ts_code"], keep="last")
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df["stock_code"] = df["ts_code"].apply(ts_code_to_stock_code)
        return df
    except Exception as e:
        logger.error(f"按交易日获取 daily_basic 失败: {e}")
        return pd.DataFrame(columns=DAILY_BASIC_FIELDS)

# 保存运行时间戳
def save_timestamp():
    """保存当前运行的时间戳"""
    timestamp_dir = os.path.dirname(TIMESTAMP_FILE)
    if not os.path.exists(timestamp_dir):
        os.makedirs(timestamp_dir)
    
    timestamp_data = {
        'last_run': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(TIMESTAMP_FILE, 'w') as f:
        json.dump(timestamp_data, f)

# 获取上次运行时间戳
def get_last_timestamp():
    """获取上次运行的时间戳"""
    if not os.path.exists(TIMESTAMP_FILE):
        return None
    
    try:
        with open(TIMESTAMP_FILE, 'r') as f:
            timestamp_data = json.load(f)
        return datetime.strptime(timestamp_data['last_run'], '%Y-%m-%d %H:%M:%S')
    except Exception as e:
        print(f"读取时间戳文件出错: {e}")
        return None

# 添加一个控制日志级别的函数
def setup_logger(verbose=False):
    """配置日志，可控制详细程度"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    log_file = os.path.join(log_dir, f'update_{datetime.now().strftime("%Y%m%d")}.log')
    
    # 根据详细程度设置控制台日志级别
    console_level = logging.DEBUG if verbose else logging.INFO # 提升详细模式等级
    file_level = logging.INFO # 文件日志始终详细
    
    # 设置根日志器
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)  # 文件日志始终保持详细
    
    # 清除现有处理器
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # 文件处理器
    file_handler = logging.FileHandler(log_file, encoding='utf-8') # 显式指定编码
    file_handler.setLevel(file_level)  # 使用固定的文件日志级别
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    
    # 控制台处理器 - 可控制详细程度
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    
    # 添加处理器
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    return logging.getLogger(__name__)

def get_last_trading_date(processed_dir):
    """获取已处理数据的最后交易日"""
    try:
        stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        if not stock_files:
            return None, {}

        print("检查现有数据的最后交易日...")
        date_counts = {}  # 用于统计每个日期的文件数量
        stock_dates = {}  # 记录每个股票的最后日期
        date_to_codes = {} # --- 新增：记录日期到代码的映射 ---
        total_files = 0

        # 检查所有文件以确保获取真实的最后交易日
        for file in tqdm(stock_files, desc="检查数据日期"): # 更新进度条描述
            try:
                stock_code = file.replace('_daily.pkl', '')
                data = pd.read_pickle(os.path.join(processed_dir, file))
                if data is not None and not data.empty:
                    # 确保日期索引是datetime类型
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)
                    last_date = data.index.max()
                    date_str = last_date.strftime('%Y-%m-%d')
                    date_counts[date_str] = date_counts.get(date_str, 0) + 1
                    stock_dates[stock_code] = last_date
                    # --- 新增：填充 date_to_codes ---
                    if date_str not in date_to_codes:
                        date_to_codes[date_str] = []
                    date_to_codes[date_str].append(stock_code)
                    # --- 结束新增 ---
                    total_files += 1
            except Exception as e:
                # 可以选择性地记录错误日志
                # logger.warning(f"读取文件 {file} 时出错: {e}")
                continue

        if date_counts:
            # 找出最新的日期
            latest_date = max(pd.to_datetime(list(date_counts.keys())))
            latest_date_str = latest_date.strftime('%Y-%m-%d')
            print(f"\n最新的交易日: {latest_date_str}")

            # 打印日期统计信息
            print("\n最后交易日统计:")
            # --- 修改打印逻辑 ---
            for date_str, count in sorted(date_counts.items()):
                percentage = (count / total_files) * 100 if total_files > 0 else 0
                print(f"{date_str}: {count}个文件 ({percentage:.2f}%)")
                # 如果不是最新日期，打印股票代码示例
                if date_str != latest_date_str:
                    codes_for_this_date = date_to_codes.get(date_str, [])
                    if codes_for_this_date:
                         # --- 修改：移除显示限制，打印所有代码 ---
                         # display_limit = 5
                         # codes_display = ', '.join(codes_for_this_date[:display_limit])
                         # if len(codes_for_this_date) > display_limit:
                         #     codes_display += '...'
                         codes_display = ', '.join(codes_for_this_date) # 直接连接所有代码
                         print(f"  股票代码: {codes_display}") # 修改提示文字
                         # --- 结束修改 ---
            # --- 结束修改 ---

            # 找出需要更新的股票 (逻辑保持不变)
            outdated_stocks = [code for code, date in stock_dates.items() if date < latest_date]
            if outdated_stocks:
                print(f"\n需要更新到 {latest_date_str} 的股票数量: {len(outdated_stocks)}")
                print(f"示例股票代码: {', '.join(outdated_stocks[:5])}...")

            return latest_date, stock_dates

        return None, {}

    except Exception as e:
        print(f"获取最后交易日时出错: {e}")
        return None, {}

def check_data_consistency(stock_code, new_data, old_data, logger):
    """检查数据一致性，通过比较前日收盘价来检测除权除息"""
    try:
        # 确保索引是datetime类型并且日期格式正确
        if not isinstance(new_data.index, pd.DatetimeIndex):
            new_data.index = pd.to_datetime(new_data.index, errors='coerce')
        if not isinstance(old_data.index, pd.DatetimeIndex):
            old_data.index = pd.to_datetime(old_data.index, errors='coerce')
        
        # 确保两个DataFrame都有需要的列
        required_columns = ['收盘']
        
        # 检查并重命名新数据的列（如果需要）
        column_mapping = {
            'close': '收盘',
            'Close': '收盘',
            'CLOSE': '收盘'
        }
        
        for eng_col, chn_col in column_mapping.items():
            if chn_col not in new_data.columns and eng_col in new_data.columns:
                new_data = new_data.rename(columns={eng_col: chn_col})
        
        # 检查是否有必需的列
        if not all(col in new_data.columns for col in required_columns) or \
           not all(col in old_data.columns for col in required_columns):
            logger.error(f"股票{stock_code}数据列名不匹配")
            return False
        
        # 获取重叠的日期范围并优化比较方法
        common_dates = sorted(old_data.index.intersection(new_data.index))
        if len(common_dates) < 2:  # 需要至少两天的数据来比较
            return False
        
        # 直接使用矢量化操作比较价格差异
        old_close = old_data.loc[common_dates, '收盘'].astype(float)
        new_close = new_data.loc[common_dates, '收盘'].astype(float)
        
        # 使用向量化操作简化计算
        price_diff = abs(old_close - new_close)
        significant_diff = (price_diff > 0.001)
        
        if significant_diff.any():
            first_diff_idx = significant_diff[significant_diff].index[0]
            logger.info(f"股票{stock_code}在{first_diff_idx.strftime('%Y-%m-%d')}检测到前复权数据变化")
            return True
        
        return False
        
    except Exception as e:
        logger.error(f"检查数据一致性时出错 - {stock_code}: {e}")
        return False

def merge_daily_basic_into_stock(stock_code, processed_dir, pro, data_processor, logger, start_date=None, end_date=None):
    """
    将 Tushare daily_basic 字段按日期追加到现有 PKL，不改动已有指标/价格列。
    只填充新列或原列中的空值，不覆盖已有有效值。
    """
    pkl_path = os.path.join(processed_dir, f"{stock_code}_daily.pkl")
    if not os.path.exists(pkl_path):
        logger.warning(f"股票 {stock_code} 本地 PKL 不存在，跳过 daily_basic 合并")
        return False

    try:
        existing_df = pd.read_pickle(pkl_path)
    except Exception as e:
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
    end_dt = existing_df.index.max()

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
    except Exception as e:
        logger.error(f"保存 {stock_code} daily_basic 合并结果失败: {e}")
        return False


def normalize_tushare_daily_df(raw_df: pd.DataFrame, logger) -> pd.DataFrame:
    """将 TuShare 前复权日线表规范为本地 PKL 使用的列/索引。"""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    if "trade_date" not in raw_df.columns or "ts_code" not in raw_df.columns:
        logger.error("TuShare 日线数据缺少 trade_date 或 ts_code 列")
        return pd.DataFrame()

    df = raw_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df = df[~df["trade_date"].isna()]
    df["code"] = df["ts_code"].apply(ts_code_to_stock_code)

    df["开盘"] = _pick_price_column(df, "open")
    df["最高"] = _pick_price_column(df, "high")
    df["最低"] = _pick_price_column(df, "low")
    df["收盘"] = _pick_price_column(df, "close")
    if "vol" in df.columns:
        df["成交量"] = df["vol"]
    if "amount" in df.columns:
        df["成交额"] = df["amount"] * 1000  # TuShare 为千元，这里转为元以贴近原数据
    if "pct_chg" in df.columns:
        df["涨跌幅"] = df["pct_chg"]
    if "change" in df.columns:
        df["涨跌额"] = df["change"]

    if "pre_close" in df.columns:
        base = df["pre_close"].replace(0, np.nan)
        df["振幅"] = (df["最高"] - df["最低"]) / base * 100
    elif "收盘" in df.columns:
        base = df["收盘"].replace(0, np.nan)
        df["振幅"] = (df["最高"] - df["最低"]) / base * 100

    numeric_cols = ["开盘", "最高", "最低", "收盘", "成交量", "成交额", "涨跌幅", "涨跌额", "振幅"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    keep_cols = ["code", "trade_date"] + [c for c in numeric_cols if c in df.columns]
    df = df[keep_cols]
    df = df.dropna(subset=["trade_date", "收盘"])
    df = df.drop_duplicates(subset=["code", "trade_date"], keep="last")
    df = df.sort_values(["code", "trade_date"])
    return df


def merge_tushare_daily_into_pkl(stock_code: str, new_df: pd.DataFrame, processed_dir: str, data_processor: DataProcessor, logger) -> bool:
    """将 TuShare 日线数据合并到本地 PKL。"""
    try:
        if new_df is None or new_df.empty:
            logger.warning(f"股票 {stock_code} 日线数据为空，跳过")
            return False

        if not isinstance(new_df.index, pd.DatetimeIndex):
            new_df.index = pd.to_datetime(new_df.index, errors="coerce")
        new_df = new_df[~new_df.index.isna()].sort_index()

        numeric_cols = ["开盘", "最高", "最低", "收盘", "成交量", "成交额", "涨跌幅", "涨跌额", "振幅"]
        for col in numeric_cols:
            if col in new_df.columns:
                new_df[col] = pd.to_numeric(new_df[col], errors="coerce")

        pkl_path = os.path.join(processed_dir, f"{stock_code}_daily.pkl")
        if os.path.exists(pkl_path):
            old_df = pd.read_pickle(pkl_path)
            if not isinstance(old_df.index, pd.DatetimeIndex):
                old_df.index = pd.to_datetime(old_df.index, errors="coerce")
            old_df = old_df[~old_df.index.isna()].sort_index()

            merged = old_df.copy()
            merged.update(new_df)
            merged = pd.concat([merged, new_df[~new_df.index.isin(merged.index)]])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            data_processor.save_stock_data(stock_code, merged)
            return True

        processed = data_processor.process_stock_data(stock_code, new_df)
        if processed is None or processed.empty:
            logger.error(f"股票 {stock_code} 处理后数据为空")
            return False
        data_processor.save_stock_data(stock_code, processed)
        return True
    except Exception as e:
        logger.error(f"合并股票 {stock_code} TuShare 日线时出错: {e}")
        return False


def update_tushare_daily_to_pkl(config, logger, start_date=None, end_date=None, stocks=None, verbose=False):
    """调用 TuShareDataManager 更新日线并合并到 processed/*.pkl。"""
    processed_dir = os.path.join(config.DATA_PATH, "processed")
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)

    data_processor = DataProcessor(config.DATA_PATH)

    try:
        settings = TushareSettings.from_env(token=load_tushare_token(), log_level=logger.getEffectiveLevel())
        manager = TushareDataManager(settings=settings)
    except Exception as e:
        logger.error(f"初始化 TuShareDataManager 失败: {e}")
        return 0, []

    try:
        ts_codes = [to_ts_code(c) for c in stocks] if stocks else None
        manager.update_daily_bars(ts_codes=ts_codes, start_date=start_date, end_date=end_date)
    except Exception as e:
        logger.error(f"调用 TuShare 日线更新失败: {e}")
        return 0, stocks or []

    qfq_path: Path = manager.settings.daily_qfq_path
    if not qfq_path.exists():
        logger.error(f"未找到前复权日线文件: {qfq_path}")
        return 0, stocks or []

    try:
        qfq_df = pd.read_parquet(qfq_path)
    except Exception as e:
        logger.error(f"读取前复权日线文件失败: {e}")
        return 0, stocks or []

    if stocks:
        stock_set = set(stocks)
        qfq_df = qfq_df[qfq_df["ts_code"].str.split(".").str[0].isin(stock_set)]

    if qfq_df.empty:
        logger.warning("筛选后的 TuShare 日线数据为空")
        return 0, stocks or []

    normalized = normalize_tushare_daily_df(qfq_df, logger)
    if normalized.empty:
        logger.warning("标准化后的 TuShare 日线数据为空")
        return 0, stocks or []

    success = 0
    failed = []
    for code, code_df in tqdm(normalized.groupby("code"), desc="合并 TuShare 日线"):
        per_code_df = code_df.set_index("trade_date")
        if merge_tushare_daily_into_pkl(code, per_code_df, processed_dir, data_processor, logger):
            success += 1
        else:
            failed.append(code)

    logger.info(f"TuShare 日线合并完成：成功 {success} 只股票，失败 {len(failed)} 只")
    if failed:
        logger.warning(f"失败示例: {failed[:10]}")
    return success, failed


def process_batch(batch, data_loader, data_processor, processed_dir, outdated_stocks, logger, verbose=False):
    """处理单个批次的股票数据"""
    success_count = 0
    error_count = 0
    error_stocks = []
    need_rewrite_stocks = set()
    
    # 批量获取数据
    batch_data = data_loader.get_daily_data_batch(batch, verbose=verbose)
    
    # 添加短暂延迟，避免CPU过载和可能的API限流
    time.sleep(0.5)  # 添加0.5秒延迟
    
    # 处理每只股票的数据
    for stock_code, new_data in batch_data.items():
        try:
            if new_data is not None and not new_data.empty:
                # 检查日期有效性
                now = datetime.now()
                if isinstance(new_data.index, pd.DatetimeIndex):
                    future_dates = new_data.index[new_data.index > now]
                    if len(future_dates) > 0:
                        logger.warning(f"警告：股票{stock_code}数据包含未来日期: {future_dates}")
                        # 移除未来日期
                        new_data = new_data[new_data.index <= now]
                        if new_data.empty:
                            logger.error(f"股票{stock_code}移除未来日期后数据为空")
                            error_count += 1
                            error_stocks.append(stock_code)
                            continue
                
                # 检查现有数据
                existing_file = os.path.join(processed_dir, f'{stock_code}_daily.pkl')
                
                # 添加日志以便调试
                logger.info(f"处理股票 {stock_code} 数据")
                logger.info(f"新数据范围: {new_data.index.min()} 到 {new_data.index.max()}")
                
                if os.path.exists(existing_file):
                    old_data = pd.read_pickle(existing_file)
                    if old_data is not None and not old_data.empty:
                        # 确保索引是datetime类型
                        if not isinstance(new_data.index, pd.DatetimeIndex):
                            new_data.index = pd.to_datetime(new_data.index)
                        if not isinstance(old_data.index, pd.DatetimeIndex):
                            old_data.index = pd.to_datetime(old_data.index)
                        
                        # 检查数据一致性
                        if check_data_consistency(stock_code, new_data, old_data, logger):
                            need_rewrite_stocks.add(stock_code)
                            logger.info(f"股票{stock_code}检测到前复权数据变化，将重新获取全部历史数据")
                            continue
                        
                        # 合并数据前记录数据状态
                        logger.info(f"合并前旧数据范围: {old_data.index.min()} 到 {old_data.index.max()}")
                        
                        # 合并数据
                        merged_data = pd.concat([old_data, new_data])
                        merged_data = merged_data[~merged_data.index.duplicated(keep='last')]
                        merged_data = merged_data.sort_index()
                        
                        logger.info(f"合并后数据范围: {merged_data.index.min()} 到 {merged_data.index.max()}")
                        
                        # 确保数据被正确保存
                        try:
                            data_processor.save_stock_data(stock_code, merged_data)
                            logger.info(f"股票 {stock_code} 数据已保存")
                            success_count += 1
                        except Exception as e:
                            logger.error(f"保存股票 {stock_code} 数据时出错: {e}")
                            error_count += 1
                            error_stocks.append(stock_code)
                    else:
                        processed_data = data_processor.process_stock_data(stock_code, new_data)
                        if processed_data is not None and not processed_data.empty:
                            data_processor.save_stock_data(stock_code, processed_data)
                            # 验证保存
                            verify_data = pd.read_pickle(existing_file)
                            if verify_data is not None and not verify_data.empty:
                                logger.info(f"股票 {stock_code} 新数据成功保存并验证")
                                success_count += 1
                                
                            else:
                                logger.error(f"股票 {stock_code} 新数据保存后验证失败")
                                error_count += 1
                                error_stocks.append(stock_code)
                else:
                    # 新建数据文件
                    try:
                        processed_data = data_processor.process_stock_data(stock_code, new_data)
                        if processed_data is not None and not processed_data.empty:
                            data_processor.save_stock_data(stock_code, processed_data)
                            # 验证保存
                            verify_data = pd.read_pickle(existing_file)
                            if verify_data is not None and not verify_data.empty:
                                logger.info(f"股票 {stock_code} 新数据成功保存并验证")
                                success_count += 1
                                
                            else:
                                logger.error(f"股票 {stock_code} 新数据保存后验证失败")
                                error_count += 1
                                error_stocks.append(stock_code)
                    except Exception as e:
                        logger.error(f"保存股票 {stock_code} 新数据时出错: {e}")
                        error_count += 1
                        error_stocks.append(stock_code)
            else:
                error_count += 1
                error_stocks.append(stock_code)
                logger.error(f"股票 {stock_code} 获取到的数据为空")
        except Exception as e:
            error_count += 1
            error_stocks.append(stock_code)
            logger.error(f"处理股票 {stock_code} 时出错: {e}")
    
    return success_count, error_count, error_stocks, need_rewrite_stocks

def verify_all_stocks_data(config, logger):
    """验证所有股票数据的完整性和最新性"""
    processed_dir = os.path.join(config.DATA_PATH, 'processed')
    data_loader = DataLoader(config)
    
    # 获取最新的交易日期
    latest_trading_date = data_loader.get_last_valid_trading_date()
    if latest_trading_date is None:
        logger.error("无法获取最新交易日期，验证失败")
        return False
    
    target_date_str = latest_trading_date.strftime('%Y%m%d')
    logger.info(f"目标最新交易日期: {target_date_str}")
    
    # 获取所有股票文件
    files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
    
    total_files = len(files)
    incomplete_stocks = []
    outdated_stocks = []
    future_date_stocks = []
    error_stocks = []
    
    logger.info(f"开始验证 {total_files} 只股票的数据...")
    
    for file in tqdm(files, desc="验证数据"):
        try:
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(processed_dir, file)
            
            # 读取数据
            data = pd.read_pickle(file_path)
            if data is None or data.empty:
                error_stocks.append(stock_code)
                continue
                
            # 确保索引是日期类型
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)
            
            # 检查未来日期
            now = datetime.now()
            future_dates = data.index[data.index > now]
            if len(future_dates) > 0:
                future_date_stocks.append((stock_code, future_dates))
                # 移除未来日期并保存
                fixed_data = data[data.index <= now]
                if not fixed_data.empty:
                    data_processor = DataProcessor(config.DATA_PATH)
                    data_processor.save_stock_data(stock_code, fixed_data)
                    # 更新数据为修复后的数据
                    data = fixed_data
                
            # 获取数据的日期范围
            first_date = data.index.min()
            last_date = data.index.max()
            
            # 检查最新性
            if last_date < latest_trading_date:
                outdated_stocks.append(stock_code)
            
            # 检查数据连续性
            date_range = pd.date_range(start=first_date, end=last_date, freq='B')  # 工作日
            missing_dates = set(date_range) - set(data.index)
            trading_calendar = data_loader.get_trading_calendar()
            
            # 仅考虑交易日里的缺失日期
            if trading_calendar is not None:
                missing_trading_dates = [d for d in missing_dates if d in trading_calendar]
                if len(missing_trading_dates) > 0:
                    incomplete_stocks.append((stock_code, len(missing_trading_dates)))
            
        except Exception as e:
            error_stocks.append(stock_code)
    
    # 输出简洁的汇总信息
    logger.info(f"\n验证完成：共 {total_files} 只股票")
    
    if future_date_stocks:
        logger.warning(f"发现 {len(future_date_stocks)} 只股票包含未来日期")
        logger.warning(f"示例: {future_date_stocks[0][0]}包含未来日期{future_date_stocks[0][1][0].strftime('%Y-%m-%d')}")
        logger.info("已自动修复这些股票数据")
    
    if incomplete_stocks:
        logger.warning(f"发现 {len(incomplete_stocks)} 只股票数据不完整")
        worst_5 = sorted(incomplete_stocks, key=lambda x: x[1], reverse=True)[:5]
        logger.warning(f"缺失交易日最多的5只股票: {', '.join([f'{code}(缺{days}天)' for code, days in worst_5])}")
    
    if outdated_stocks:
        logger.warning(f"发现 {len(outdated_stocks)} 只股票数据不是最新")
        logger.warning(f"示例: {', '.join(outdated_stocks[:5])}")
    
    if error_stocks:
        logger.error(f"验证出错: {len(error_stocks)} 只股票")
        logger.error(f"示例: {', '.join(error_stocks[:5])}")
    
    return True

def update_stock_data(config, data_loader, data_processor, logger, verbose=False, stocks_to_process=None, force_full_history=False):
    """更新股票数据 (可指定股票列表和是否强制全历史)"""
    logger.debug(f"进入 update_stock_data: stocks_to_process={stocks_to_process}")
    # 添加CPU使用率监控
    try:
        import psutil
        def get_cpu_usage():
            return psutil.cpu_percent(interval=0.1)
        
        def should_throttle():
            # 如果CPU使用率超过80%，则减缓处理速度
            return get_cpu_usage() > 80
        
        has_psutil = True
    except ImportError:
        # 如果没有psutil库，则禁用此功能
        def should_throttle():
            return False
        has_psutil = False
        logger.info("未安装psutil库，无法监控CPU使用率")
    
    if has_psutil:
        logger.info(f"当前CPU使用率: {get_cpu_usage()}% - 开始历史数据处理")
    
    processed_dir = os.path.join(config.DATA_PATH, 'processed')
    if not os.path.exists(processed_dir): os.makedirs(processed_dir)
    
    # 获取最后有效交易日 (如果 DataLoader 初始化时没获取，这里再获取一次)
    last_valid_trading_date = data_loader.get_last_valid_trading_date()
    if last_valid_trading_date is None:
        logger.error("获取最后有效交易日失败")
        return False, [], set() # 返回失败状态和空的错误/重写列表
    logger.info(f"历史更新目标 - 最后有效交易日: {last_valid_trading_date.strftime('%Y-%m-%d')}")
    end_date = last_valid_trading_date.strftime('%Y%m%d')

    # 获取需要处理的股票列表
    if stocks_to_process:
        target_stock_codes = stocks_to_process
        logger.info(f"将处理指定的 {len(target_stock_codes)} 只股票的历史数据")
    else:
        stock_list = data_loader.get_stock_list()
        if stock_list is None or stock_list.empty:
            logger.error("获取股票列表失败")
            return False, [], set()
        target_stock_codes = stock_list['code'].tolist()
        logger.info(f"将处理全部 {len(target_stock_codes)} 只股票的历史数据")

    # 确定每只股票的起始日期
    stock_start_dates = {}

    if force_full_history: # 全局强制标志优先
        logger.info("强制重新获取所有指定股票的完整历史数据")
        start_date_default = "20100101" # 或者从配置读取
        for code in target_stock_codes:
            stock_start_dates[code] = start_date_default
    else: # 非全局强制，按需处理
        # 检查现有数据，确定起始日期
        _, stock_dates = get_last_trading_date(processed_dir) # 传入目标列表
        last_timestamp = get_last_timestamp() # 需要时间戳来判断是否重下昨天

        for code in target_stock_codes:
            if code in stock_dates:
                last_local_date = stock_dates[code]
                # 如果本地数据不是最新的
                if last_local_date < last_valid_trading_date:
                    # 如果需要重下昨天，并且本地日期正好是目标日期的前一天
                    if last_local_date == last_valid_trading_date - timedelta(days=1):
                         start_dt = last_local_date # 从昨天开始获取，以覆盖昨天
                    else:
                         start_dt = last_local_date + timedelta(days=1) # 从今天开始获取
                    stock_start_dates[code] = start_dt.strftime('%Y%m%d')
                # 如果本地已经是最新 (last_local_date == last_valid_trading_date)
                elif last_local_date == last_valid_trading_date:
                    # 数据已是最新且无需重下
                    logger.debug(f"股票 {code} 本地数据已是最新 ({last_local_date.strftime('%Y-%m-%d')}) 且无需重下，跳过历史更新触发（除非被强制）")
                    # 注意：这里不设置 stock_start_dates[code]，后续会被过滤掉
            else:
                # 本地没有该股票数据，获取完整历史
                logger.info(f"股票 {code} 本地无数据，获取完整历史")
                stock_start_dates[code] = "20100101"

    # 过滤掉实际上不需要更新的股票 (约 560 行)
    stocks_to_update_history = list(stock_start_dates.keys())
    if not stocks_to_update_history:
        logger.info("所有指定股票的历史数据均无需更新。")
        return True, [], set() # 成功，无错误，无重写需求

    logger.info(f"共 {len(stocks_to_update_history)} 只股票需要进行历史数据更新/检查")
    if verbose and len(stocks_to_update_history) < 20:
        logger.debug(f"待更新列表: {stocks_to_update_history}")
    elif verbose:
        logger.debug(f"待更新列表 (部分): {stocks_to_update_history[:10]}...")
        
    # --- 开始分批处理历史数据 --- #
    total_success = 0
    total_errors = 0
    all_error_stocks = []
    all_rewrite_stocks = set() # 存储因复权问题需要重写的股票代码
    
    batch_size = config.BATCH_SIZE if hasattr(config, 'BATCH_SIZE') else 300 # 从配置读取，或默认
    batches = [stocks_to_update_history[i:i+batch_size] for i in range(0, len(stocks_to_update_history), batch_size)]
    
    # 使用 partial 传递固定参数
    process_history_batch_partial = partial(
        process_history_batch, # 需要一个新的函数处理历史批次
        data_loader=data_loader,
        data_processor=data_processor,
        processed_dir=processed_dir,
        stock_start_dates=stock_start_dates, # 传递起始日期字典
        logger=logger,
        verbose=verbose
    )
    
    # 使用线程池并发处理
    max_workers = config.MAX_WORKERS if hasattr(config, 'MAX_WORKERS') else 4
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_history_batch_partial, batch) for batch in batches]
        
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="历史更新进度"): 
            try:
                # CPU 节流
                if has_psutil and should_throttle():
                    logger.info(f"CPU使用率高({get_cpu_usage()}%)，暂停0.5秒")
                    time.sleep(0.5)
                
                # 获取批处理结果
                success_count, error_count, error_stocks, need_rewrite_stocks = future.result()
                total_success += success_count
                total_errors += error_count
                all_error_stocks.extend(error_stocks)
                all_rewrite_stocks.update(need_rewrite_stocks)
            except Exception as e:
                logger.error(f"处理历史数据批次时发生未捕获错误: {e}")
    
    # --- 处理需要重写完整历史的股票 --- #
    rewrite_count = 0
    if all_rewrite_stocks:
        logger.info(f"\n检测到 {len(all_rewrite_stocks)} 只股票可能因复权变化需要重写完整历史")
        rewrite_batches = [list(all_rewrite_stocks)[i:i+batch_size] for i in range(0, len(all_rewrite_stocks), batch_size)]
        
        # 重新获取这些股票的完整历史数据
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures_rewrite = []
            full_history_start = "20100101"
            for batch in rewrite_batches:
                # 调用 DataLoader 获取完整数据
                future = executor.submit(data_loader.get_daily_data_batch, batch, start=full_history_start, end=end_date, verbose=verbose)
                futures_rewrite.append((batch, future))
            
            for batch, future in tqdm(futures_rewrite, desc="重写复权数据"): 
                try:
                     # CPU 节流
                    if has_psutil and should_throttle(): time.sleep(0.5)
                    
                    batch_data = future.result()
                    for stock_code, full_data in batch_data.items():
                        if full_data is not None and not full_data.empty:
                            # 直接处理并保存完整数据 (覆盖旧文件)
                            processed_data = data_processor.process_stock_data(stock_code, full_data)
                            if processed_data is not None and not processed_data.empty:
                                data_processor.save_stock_data(stock_code, processed_data)
                                rewrite_count += 1
                                # 从错误列表中移除 (如果之前有错误的话)
                                if stock_code in all_error_stocks: all_error_stocks.remove(stock_code)
                                if stock_code in all_rewrite_stocks: all_rewrite_stocks.remove(stock_code) # 标记已处理
                        else:
                            logger.error(f"重写股票 {stock_code} 时未能获取到完整数据")
                except Exception as e:
                    logger.error(f"重写批次 {batch} 数据时出错: {e}")
        
        # 检查是否还有未成功重写的
        if all_rewrite_stocks: # 如果集合非空，说明有重写失败的
            logger.error(f"有 {len(all_rewrite_stocks)} 只股票未能成功重写历史数据: {list(all_rewrite_stocks)[:10]}...")
            all_error_stocks.extend(list(all_rewrite_stocks)) # 加入总错误列表

    # --- 最终统计 --- #
    logger.info("\n历史数据更新完成统计:")
    logger.info(f"成功更新/检查: {total_success} 只股票")
    logger.info(f"成功重写复权: {rewrite_count} 只股票")
    # total_errors 是初始更新失败的 + 重写失败的
    final_error_count = len(set(all_error_stocks)) # 去重后的最终错误数
    logger.info(f"更新/重写失败: {final_error_count} 只股票")
    if final_error_count > 0:
        logger.warning("失败股票代码 (部分):")
        logger.warning(', '.join(list(set(all_error_stocks))[:10]) + ('...' if final_error_count > 10 else ''))
        
    return (final_error_count == 0), all_error_stocks, set() # 返回成功状态(无错误)，错误列表，空的重写列表（因为已处理）

def process_history_batch(batch, data_loader, data_processor, processed_dir, stock_start_dates, logger, verbose=False):
    """处理单个批次的股票历史数据更新 (使用线程池并发获取)"""
    success_count = 0
    error_count = 0
    error_stocks = []
    need_rewrite_stocks = set()
    
    # --- 并发获取数据 ---
    batch_data = {}
    futures_map = {}
    # 从配置或默认值获取线程数
    max_workers_batch = getattr(config, 'MAX_WORKERS_BATCH', 10) # 批内并发数，可调整

    logger.debug(f"批处理 {batch[:5]}... (共 {len(batch)} 只), 使用 {max_workers_batch} 个线程并发获取数据")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers_batch) as executor:
        # 为每只股票提交获取数据的任务
        for stock_code in batch:
            start_date = stock_start_dates.get(stock_code, "20100101")
            end_date = datetime.now().strftime('%Y%m%d')
            # 使用 functools.partial 包装函数和参数
            fetch_func = partial(data_loader.get_daily_data, stock_code, start=start_date, end=end_date, verbose=verbose)
            future = executor.submit(fetch_func)
            futures_map[future] = stock_code # 存储 future 和 stock_code 的映射

        # 处理完成的任务
        for future in concurrent.futures.as_completed(futures_map):
            stock_code = futures_map[future]
            try:
                stock_data = future.result()
                if stock_data is not None and not stock_data.empty:
                    batch_data[stock_code] = stock_data
                    logger.debug(f"成功获取股票 {stock_code} 数据 (起始: {stock_start_dates.get(stock_code, '默认')})")
                else:
                    logger.warning(f"股票 {stock_code} 未能获取到数据 (起始日期: {stock_start_dates.get(stock_code, '默认')})")
                    # 即使数据为空，也加入error列表，因为我们期望获取到数据
                    error_count += 1
                    error_stocks.append(stock_code)
            except Exception as e:
                logger.error(f"并发获取股票 {stock_code} 数据时出错: {e}")
                error_count += 1
                error_stocks.append(stock_code)

    logger.debug(f"批处理 {batch[:5]}... 数据获取完成，获取到 {len(batch_data)}/{len(batch)} 只股票的数据")
    # time.sleep(0.2) # 获取数据后可以不需要暂停了

    # --- 顺序处理获取到的数据 ---
    for stock_code in batch: # 仍然遍历请求的股票代码，确保处理所有请求
        try:
            # 检查是否在错误列表中，如果是，则跳过处理
            if stock_code in error_stocks:
                 logger.debug(f"跳过处理出错的股票 {stock_code}")
                 continue

            new_data = batch_data.get(stock_code)

            # 如果 new_data 为 None 或 empty，说明并发获取时就失败或返回空，已经在上面记录错误
            if new_data is None or new_data.empty:
                # 确认是否已记录错误，如果未记录则补充记录（理论上不太可能发生）
                if stock_code not in error_stocks:
                    logger.error(f"股票 {stock_code} 在处理阶段发现数据为空，但未记录错误，补充记录。")
                    error_count += 1
                    error_stocks.append(stock_code)
                continue # 跳过后续处理

            # 检查日期有效性 (移除未来日期)
            now_dt = pd.Timestamp(datetime.now().date()) # 只比较日期
            if isinstance(new_data.index, pd.DatetimeIndex):
                future_dates = new_data.index[new_data.index > now_dt]
                if not future_dates.empty:
                    logger.warning(f"警告：股票 {stock_code} 历史数据包含未来日期: {future_dates.strftime('%Y-%m-%d').tolist()}，将移除")
                    new_data = new_data[new_data.index <= now_dt]
                    if new_data.empty:
                        logger.error(f"股票 {stock_code} 移除未来日期后数据为空")
                        raise ValueError("移除未来日期后数据为空") # 抛出错误计入失败

            # 检查现有数据
            existing_file = os.path.join(processed_dir, f'{stock_code}_daily.pkl')

            if os.path.exists(existing_file):
                old_data = pd.read_pickle(existing_file)
                if old_data is not None and not old_data.empty:
                    if not isinstance(old_data.index, pd.DatetimeIndex):
                        old_data.index = pd.to_datetime(old_data.index)

                    # 检查数据一致性 (复权)
                    # 只在新旧数据有重叠时检查
                    common_start = max(old_data.index.min(), new_data.index.min())
                    common_end = min(old_data.index.max(), new_data.index.max())
                    if common_start <= common_end:
                        # 确保传递给 check_data_consistency 的是副本，避免修改原始 new_data
                        if check_data_consistency(stock_code, new_data.loc[common_start:common_end].copy(), old_data.loc[common_start:common_end].copy(), logger):
                            logger.info(f"股票 {stock_code} 检测到历史数据不一致(可能因复权调整)，标记为需要重写完整历史")
                            need_rewrite_stocks.add(stock_code)
                            # 这里不立即返回错误，先完成其他股票处理，后续统一重写
                            continue # 跳过合并步骤

                    # 合并数据
                    # 更安全的合并：优先使用新数据更新旧数据中重叠的部分，然后添加新数据中不重叠的部分
                    old_data_copy = old_data.copy() # 操作副本以防万一
                    old_data_copy.update(new_data) # 用新数据更新旧数据中重叠的部分
                    merged_data = pd.concat([old_data_copy, new_data[~new_data.index.isin(old_data_copy.index)]]) # 添加新数据中不重叠的部分
                    merged_data = merged_data.sort_index()

                    logger.debug(f"股票 {stock_code}: 合并历史数据，范围 {merged_data.index.min().date()} 到 {merged_data.index.max().date()}")
                    data_processor.save_stock_data(stock_code, merged_data)
                    success_count += 1
                else:
                    # 旧数据文件存在但为空，直接保存新数据
                    processed_data = data_processor.process_stock_data(stock_code, new_data)
                    if processed_data is not None and not processed_data.empty:
                        data_processor.save_stock_data(stock_code, processed_data)
                        success_count += 1
                    else:
                         raise ValueError("处理后的数据为空")
            else:
                # 本地无旧文件，直接处理并保存新数据
                processed_data = data_processor.process_stock_data(stock_code, new_data)
                if processed_data is not None and not processed_data.empty:
                    data_processor.save_stock_data(stock_code, processed_data)
                    success_count += 1
                else:
                    raise ValueError("处理后的新数据为空")
            # else: 如果 stock_code 不在 batch 里，理论上不应发生

        except Exception as e:
            logger.error(f"处理股票 {stock_code} 历史数据时出错: {e}")
            # 确保错误只记录一次
            if stock_code not in error_stocks:
                error_count += 1
                error_stocks.append(stock_code)
            # 如果因复权检查失败，也需要记录
            if stock_code in need_rewrite_stocks:
                 need_rewrite_stocks.remove(stock_code) # 避免重复记录

    # 确保最终返回的 success_count + error_count (+ rewrite) 大致等于 batch size
    final_error_count = len(set(error_stocks)) # 去重后的错误数
    final_success_count = len(batch) - final_error_count - len(need_rewrite_stocks)
    # 修正 success_count，避免因 continue 导致计数不准
    success_count = max(0, final_success_count) # 确保不为负

    logger.debug(f"批处理 {batch[:5]}... 处理完成. 成功: {success_count}, 失败: {final_error_count}, 待重写: {len(need_rewrite_stocks)}")

    return success_count, final_error_count, list(set(error_stocks)), need_rewrite_stocks

def verify_update(processed_dir):
    """验证数据更新"""
    print("\n验证数据更新...")
    try:
        files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        if not files:
            print("错误: 没有找到数据文件")
            return
        
        date_counts = {}  # 用于统计每个日期的文件数量
        total_files = 0
        
        for file in tqdm(files, desc="检查更新结果"):
            try:
                data = pd.read_pickle(os.path.join(processed_dir, file))
                if data is not None and not data.empty:
                    last_date = data.index.max()
                    date_str = last_date.strftime('%Y-%m-%d')
                    date_counts[date_str] = date_counts.get(date_str, 0) + 1
                    total_files += 1
            except Exception:
                continue
        
        if date_counts:
            print("\n更新后的日期统计:")
            for date, count in sorted(date_counts.items()):
                percentage = (count / total_files) * 100
                print(f"{date}: {count}个文件 ({percentage:.2f}%)")
            
            # 检查是否所有文件都更新到最新日期
            latest_date = max(pd.to_datetime(list(date_counts.keys())))
            latest_count = date_counts[latest_date.strftime('%Y-%m-%d')]
            if latest_count == total_files:
                print(f"\n验证成功: 所有{total_files}个文件都已更新到 {latest_date.strftime('%Y-%m-%d')}")
            else:
                print(f"\n警告: 只有{latest_count}/{total_files}个文件更新到了最新日期 {latest_date.strftime('%Y-%m-%d')}")
        else:
            print("错误: 无法获取日期统计信息")
            
    except Exception as e:
        print(f"验证更新时出错: {e}")

def verify_stock_data(stock_code, processed_dir, logger):
    """验证单个股票数据的完整性"""
    try:
        file_path = os.path.join(processed_dir, f'{stock_code}_daily.pkl')
        if not os.path.exists(file_path):
            logger.error(f"股票 {stock_code} 数据文件不存在")
            return False
            
        data = pd.read_pickle(file_path)
        if data is None or data.empty:
            logger.error(f"股票 {stock_code} 数据为空")
            return False
            
        # 检查数据的连续性
        dates = pd.to_datetime(data.index)
        date_diff = dates.to_series().diff().dt.days
        if date_diff.max() > 5:  # 允许最大间隔5天
            logger.warning(f"股票 {stock_code} 数据可能存在较大间隔")
            
        logger.info(f"股票 {stock_code} 数据范围: {dates.min()} 到 {dates.max()}")
        return True
        
    except Exception as e:
        logger.error(f"验证股票 {stock_code} 数据时出错: {e}")
        return False

def update_daily_basic_for_all(config, logger, start_date=None, end_date=None, stocks=None):
    """获取并合并 daily_basic 全量字段到本地 PKL，不影响已有指标"""
    processed_dir = os.path.join(config.DATA_PATH, 'processed')
    if not os.path.exists(processed_dir):
        logger.error("processed 目录不存在，无法合并 daily_basic")
        return 0, 0

    data_processor = DataProcessor(config.DATA_PATH)
    try:
        pro = init_tushare_client(logger)
    except Exception:
        return 0, 0

    if stocks:
        target_codes = stocks
    else:
        target_codes = [f.replace('_daily.pkl', '') for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]

    if not target_codes:
        logger.error("未找到需要处理的股票代码")
        return 0, 0

    success = 0
    failed = []
    logger.info(f"开始为 {len(target_codes)} 只股票合并 daily_basic 全量字段")

    for code in tqdm(target_codes, desc="合并 daily_basic"):
        ok = merge_daily_basic_into_stock(code, processed_dir, pro, data_processor, logger, start_date, end_date)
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
    processed_dir = os.path.join(config.DATA_PATH, 'processed')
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
        target_codes = [f.replace('_daily.pkl', '') for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]

    if not target_codes:
        logger.error("未找到需要处理的股票代码")
        return 0, []

    success = 0
    failed = []
    logger.info(f"开始批量合并 {trade_date} daily_basic，共 {len(target_codes)} 只股票")

    for code in tqdm(target_codes, desc="批量合并 daily_basic"):
        if code not in df_by_code.index:
            logger.warning(f"{trade_date} 无 {code} 的 daily_basic 数据，跳过")
            continue

        row = df_by_code.loc[code]
        row_df = pd.DataFrame([row[basic_cols]], index=[trade_dt])

        pkl_path = os.path.join(processed_dir, f"{code}_daily.pkl")
        if not os.path.exists(pkl_path):
            logger.warning(f"股票 {code} 本地 PKL 不存在，跳过 daily_basic 合并")
            continue

        try:
            existing_df = pd.read_pickle(pkl_path)
        except Exception as e:
            logger.error(f"读取 {code} PKL 失败: {e}")
            failed.append(code)
            continue

        if existing_df is None or existing_df.empty:
            logger.warning(f"股票 {code} 本地 PKL 为空，跳过 daily_basic 合并")
            continue

        if not isinstance(existing_df.index, pd.DatetimeIndex):
            existing_df.index = pd.to_datetime(existing_df.index, errors="coerce")
            existing_df = existing_df[~existing_df.index.isna()]
            if existing_df.empty:
                logger.warning(f"股票 {code} PKL 转换日期后为空，跳过 daily_basic 合并")
                continue

        # 确保包含目标交易日索引
        existing_df = existing_df.reindex(existing_df.index.union([trade_dt])).sort_index()
        merged = existing_df.combine_first(row_df)

        try:
            data_processor.save_stock_data(code, merged)
            success += 1
        except Exception as e:
            logger.error(f"保存 {code} daily_basic 合并结果失败: {e}")
            failed.append(code)

    if failed:
        logger.warning(f"{trade_date} daily_basic 合并失败 {len(failed)} 只，示例: {failed[:5]}")
    logger.info(f"{trade_date} daily_basic 合并完成：成功 {success} / {len(target_codes)}")
    return success, failed

def fix_stock_future_dates(config, logger):
    """修复股票数据中的未来日期问题"""
    processed_dir = os.path.join(config.DATA_PATH, 'processed')
    data_processor = DataProcessor(config.DATA_PATH)
    
    files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
    logger.info(f"开始检查 {len(files)} 只股票的未来日期问题...")
    
    fixed_count = 0
    error_count = 0
    
    for file in tqdm(files, desc="修复未来日期"):
        try:
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(processed_dir, file)
            
            # 读取数据
            data = pd.read_pickle(file_path)
            if data is None or data.empty:
                continue
            
            # 确保索引是日期类型
            if not isinstance(data.index, pd.DatetimeIndex):
                data.index = pd.to_datetime(data.index)
            
            # 检查未来日期
            now = datetime.now()
            future_dates = data.index[data.index > now]
            
            if len(future_dates) > 0:
                # 只保留今天及之前的数据
                fixed_data = data[data.index <= now]
                if not fixed_data.empty:
                    # 保存修复后的数据
                    data_processor.save_stock_data(stock_code, fixed_data)
                    fixed_count += 1
                    
        except Exception as e:
            logger.error(f"修复股票{stock_code}未来日期时出错: {e}")
            error_count += 1
    
    logger.info(f"完成未来日期修复：修复了 {fixed_count} 只股票的数据")
    if error_count > 0:
        logger.error(f"有 {error_count} 只股票修复失败")
    
    return fixed_count

def fix_all_data_issues(config, logger):
    """全面修复数据问题，包括未来日期、格式一致性等"""
    logger.info("开始全面检查和修复数据问题...")
    processed_dir = os.path.join(config.DATA_PATH, 'processed')
    data_processor = DataProcessor(config.DATA_PATH)
    
    if not os.path.exists(processed_dir):
        logger.info("数据目录不存在，无需修复")
        return 0, 0
    
    files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
    if not files:
        logger.info("未找到数据文件，无需修复")
        return 0, 0
    
    logger.info(f"开始检查 {len(files)} 只股票的数据问题...")
    
    fixed_count = 0
    error_count = 0
    
    # 记录异常数据以便汇总报告
    future_date_stocks = []
    invalid_date_stocks = []
    
    now = datetime.now()
    
    for file in tqdm(files, desc="修复数据问题"):
        try:
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(processed_dir, file)
            
            # 读取数据
            data = pd.read_pickle(file_path)
            if data is None or data.empty:
                continue
            
            need_save = False
            
            # 1. 确保索引是日期类型
            if not isinstance(data.index, pd.DatetimeIndex):
                old_index = data.index.copy()
                try:
                    data.index = pd.to_datetime(data.index, errors='coerce')
                    need_save = True
                    
                    # 检查是否有无效日期转换为NaT
                    if data.index.isna().any():
                        invalid_rows = data[data.index.isna()]
                        invalid_date_stocks.append((stock_code, len(invalid_rows), str(old_index[:5])))
                        # 删除无效日期行
                        data = data[~data.index.isna()]
                except Exception as e:
                    logger.error(f"修复股票{stock_code}日期格式时出错: {e}")
            
            # 2. 检查未来日期
            if not data.empty:  # 确保数据不为空
                future_dates = data.index[data.index > now]
                if len(future_dates) > 0:
                    future_date_stocks.append((stock_code, len(future_dates), future_dates.min().strftime('%Y-%m-%d')))
                    # 移除未来日期
                    data = data[data.index <= now]
                    need_save = True
            
            # 3. 保存修复后的数据
            if need_save and not data.empty:
                data_processor.save_stock_data(stock_code, data)
                fixed_count += 1
                
        except Exception as e:
            logger.error(f"修复股票{stock_code}数据时出错: {e}")
            error_count += 1
    
    # 输出汇总报告
    if future_date_stocks:
        logger.warning(f"发现 {len(future_date_stocks)} 只股票包含未来日期，已修复")
        if len(future_date_stocks) <= 10:
            for code, count, first_date in future_date_stocks:
                logger.warning(f"  股票{code}: {count}个未来日期，最早未来日期 {first_date}")
        else:
            for code, count, first_date in future_date_stocks[:5]:
                logger.warning(f"  股票{code}: {count}个未来日期，最早未来日期 {first_date}")
            logger.warning(f"  ... 以及其他 {len(future_date_stocks)-5} 只股票")
    
    if invalid_date_stocks:
        logger.warning(f"发现 {len(invalid_date_stocks)} 只股票包含无效日期格式，已修复")
        if len(invalid_date_stocks) <= 5:
            for code, count, example in invalid_date_stocks:
                logger.warning(f"  股票{code}: {count}个无效日期，示例: {example}")
        else:
            logger.warning(f"  前5只股票: {', '.join([code for code, _, _ in invalid_date_stocks[:5]])}")
    
    logger.info(f"完成数据修复：共修复 {fixed_count} 只股票的数据")
    if error_count > 0:
        logger.error(f"有 {error_count} 只股票修复失败")
    
    return fixed_count, error_count

# --- 新增：实时快照获取函数 (用于 --mode=realtime) ---
def fetch_and_save_realtime_snapshot(config, logger):
    """获取实时A股行情快照并保存为CSV"""
    try:
        logger.info("开始获取实时A股行情快照...")
        # 获取实时行情数据
        stock_data = ak.stock_zh_a_spot_em()
        
        if stock_data is None or stock_data.empty:
            logger.error("未能获取到实时行情数据。")
            return False

        logger.info(f"获取到 {len(stock_data)} 条实时记录。")
        
        # 数据清洗：处理 '-' 等无效数值，替换为 NaN 或 0
        # 注意：akshare返回的列类型可能已经是数值，但也可能包含文本
        cols_to_numeric = ['最新价', '涨跌额', '成交量', '成交额', '振幅', '最高', '最低', '今开', '昨收', '量比', '换手率', '市盈率-动态', '市净率', '总市值', '流通市值', '涨速']
        for col in cols_to_numeric:
            if col in stock_data.columns:
                stock_data[col] = pd.to_numeric(stock_data[col], errors='coerce')
                
        # 检查时间列
        if '时间' not in stock_data.columns:
            # akshare这个接口可能不返回单独的时间列，而是隐含当前时间
            stock_data['获取时间'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S') 
            logger.warning("实时数据中未找到'时间'列，已添加'获取时间'列。")

        # 定义保存路径和文件名
        realtime_dir = os.path.join(config.DATA_PATH, 'realtime_snapshots')
        if not os.path.exists(realtime_dir):
            os.makedirs(realtime_dir)
        
        # 使用带时间戳的文件名
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = os.path.join(realtime_dir, f"stock_snapshot_{timestamp_str}.csv")
        
        # 保存为 CSV
        stock_data.to_csv(filename, encoding='utf-8-sig', index=False)
        logger.info(f"实时行情快照已保存至: {filename}")
        return True

    except Exception as e:
        logger.error(f"获取或保存实时行情快照时出错: {e}")
        return False

# --- 新增：使用快照更新PKL文件的函数 (用于 --mode=update 的一部分) ---
def update_stocks_via_snapshot(stocks_to_update, snapshot_df, processed_dir, data_processor, logger, snapshot_date_ts): # 修改参数列表
    """使用提供的快照数据更新指定股票列表的PKL文件。
       注意：此函数假设调用者已通过比较 快照['昨收'] 和 PKL[停牌前最后日期]['收盘'] 确认无需历史更新。
       snapshot_date_ts: 快照数据实际代表的交易日期 (Timestamp)。
    """
    if not stocks_to_update:
        logger.info("没有需要通过快照更新的股票。")
        return 0, []

    logger.info(f"开始使用快照更新 {len(stocks_to_update)} 只股票的PKL文件 (日期: {snapshot_date_ts.date()})...") # 添加日期日志

    snapshot_df_indexed = snapshot_df.set_index('代码')
    snapshot_dt = snapshot_date_ts # 使用传入的日期

    success_count = 0
    error_list = []

    column_mapping = {
        '今开': '开盘',
        '最高': '最高',
        '最低': '最低',
        '最新价': '收盘',
        '成交量': '成交量', 
        '成交额': '成交额',
        '总市值': '总市值',
        '流通市值': '流通市值'
    }
    required_snapshot_cols = list(column_mapping.keys()) + ['昨收'] # 昨收仍需检查数据有效性

    for stock_code in tqdm(stocks_to_update, desc="快照更新PKL"): # 修改进度条描述
        try:
            pkl_file_path = os.path.join(processed_dir, f'{stock_code}_daily.pkl')

            # 检查快照数据有效性
            if stock_code not in snapshot_df_indexed.index:
                logger.warning(f"快照数据中未找到股票 {stock_code}，跳过")
                error_list.append(stock_code)
                continue

            snapshot_row = snapshot_df_indexed.loc[stock_code]
            
            if not all(col in snapshot_row.index for col in required_snapshot_cols):
                logger.error(f"股票 {stock_code} 的快照数据缺少必需列 ({required_snapshot_cols})，标记错误")
                error_list.append(stock_code)
                continue
            
            # 检查关键数值是否有效
            if pd.isna(snapshot_row['最新价']) or snapshot_row['最新价'] <= 0 or pd.isna(snapshot_row['昨收']):
                logger.warning(f"股票 {stock_code} 快照关键价格无效 (最新价: {snapshot_row['最新价']}, 昨收: {snapshot_row['昨收']})，标记错误")
                error_list.append(stock_code)
                continue
                
            # --- 构建当天数据 ---
            today_data = {}
            for snap_col, pkl_col in column_mapping.items():
                today_data[pkl_col] = snapshot_row[snap_col]

            today_df = pd.DataFrame([today_data], index=[snapshot_dt]) # 使用 snapshot_dt
            for col in ['开盘', '最高', '最低', '收盘', '成交额']:
                 if col in today_df.columns:
                     today_df[col] = today_df[col].astype(float)
            if '成交量' in today_df.columns:
                 today_df['成交量'] = today_df['成交量'].astype(float) 

            # --- 读取旧PKL并合并 --- 
            old_df = pd.read_pickle(pkl_file_path)
            if not isinstance(old_df.index, pd.DatetimeIndex):
                old_df.index = pd.to_datetime(old_df.index)
            old_df = old_df.sort_index()
            
            # 确保旧数据包含市值列，如果不存在则创建（填充为NaN）
            market_value_cols = ['总市值', '流通市值']
            for col in market_value_cols:
                if col not in old_df.columns:
                    old_df[col] = np.nan
                    logger.debug(f"股票 {stock_code}: 为旧数据添加缺失的 {col} 列")
                
            if snapshot_dt in old_df.index: # 使用 snapshot_dt
                old_df.loc[snapshot_dt] = today_df.loc[snapshot_dt] # 使用 snapshot_dt
                merged_df = old_df
                logger.debug(f"股票 {stock_code}: 替换日期 {snapshot_dt.date()} 的PKL数据") # 更新日志
            else:
                merged_df = pd.concat([old_df, today_df])
                logger.debug(f"股票 {stock_code}: 追加日期 {snapshot_dt.date()} 的PKL数据") # 更新日志
          
            # --- 保存 --- 
            data_processor.save_stock_data(stock_code, merged_df)
            success_count += 1

        except KeyError as ke:
            logger.error(f"处理股票 {stock_code} 时发生KeyError (可能是列名问题): {ke}")
            error_list.append(stock_code)
        except Exception as e:
            logger.error(f"使用快照更新股票 {stock_code} 的PKL文件时出错: {e}")
            error_list.append(stock_code)

    logger.info(f"快照更新PKL完成：成功 {success_count} 只，失败 {len(error_list)} 只")
    if error_list:
        logger.warning(f"快照更新失败的股票列表 (部分): {list(set(error_list))[:10]}...")
    return success_count, list(set(error_list)) # 返回去重后的错误列表

# 在fix_problematic_stocks函数中添加用户确认机制
def fix_problematic_stocks(config, problem_stocks, logger, verbose=False):
    """
    修复特定的有问题的股票数据文件
    1. 删除现有的可能损坏的PKL文件
    2. 强制重新获取这些股票的完整历史数据
    """
    if not problem_stocks:
        logger.info("未指定需要修复的股票，退出修复流程")
        return 0, []
    
    logger.info(f"开始修复 {len(problem_stocks)} 只有问题的股票数据...")
    processed_dir = os.path.join(config.DATA_PATH, 'processed')
    data_loader = DataLoader(config, logger=logger)
    data_processor = DataProcessor(config.DATA_PATH)
    
    # 步骤1: 显示将要删除的文件并获取用户确认
    files_to_delete = []
    for stock_code in problem_stocks:
        pkl_file = os.path.join(processed_dir, f'{stock_code}_daily.pkl')
        if os.path.exists(pkl_file):
            files_to_delete.append((stock_code, pkl_file))
    
    if files_to_delete:
        logger.info(f"\n将要删除以下 {len(files_to_delete)} 个股票数据文件:")
        for stock_code, pkl_file in files_to_delete:
            # 显示文件大小信息
            try:
                file_size = os.path.getsize(pkl_file)
                file_size_mb = file_size / (1024 * 1024)
                logger.info(f"  {stock_code}_daily.pkl ({file_size_mb:.2f} MB)")
            except:
                logger.info(f"  {stock_code}_daily.pkl")
        
        logger.info("\n这些文件将被永久删除并重新下载完整历史数据。")
        
        # 获取用户确认
        while True:
            try:
                user_input = input("\n确认删除这些文件并重新下载数据吗？(y/n): ").strip().lower()
                if user_input in ['y', 'yes', '是', 'ok']:
                    logger.info("用户确认删除，开始执行删除操作...")
                    break
                elif user_input in ['n', 'no', '否', 'cancel']:
                    logger.info("用户取消操作，退出修复流程")
                    return 0, problem_stocks
                else:
                    print("请输入 y(是) 或 n(否)")
                    continue
            except KeyboardInterrupt:
                logger.info("\n用户中断操作，退出修复流程")
                return 0, problem_stocks
            except Exception as e:
                logger.error(f"获取用户输入时出错: {e}")
                return 0, problem_stocks
    else:
        logger.info("没有找到需要删除的现有文件，直接进行数据获取")
    
    # 步骤2: 执行删除操作
    deleted_count = 0
    for stock_code, pkl_file in files_to_delete:
        try:
            os.remove(pkl_file)
            logger.info(f"已删除有问题的文件: {stock_code}_daily.pkl")
            deleted_count += 1
        except Exception as e:
            logger.error(f"删除文件 {stock_code}_daily.pkl 失败: {e}")
    
    logger.info(f"已删除 {deleted_count} 个有问题的数据文件")
    
    # 步骤3: 强制重新获取这些股票的完整历史数据
    success_stocks = []
    error_stocks = []
    
    # --- Refined determination of the *actual* latest trading date ---
    trading_calendar = data_loader.get_trading_calendar()
    if trading_calendar is None:
        logger.error("无法获取交易日历，无法执行修复")
        return deleted_count, problem_stocks # Return all as errors
    # 确保日期标准化，移除时间部分
    trading_calendar = sorted([pd.Timestamp(d).normalize() for d in trading_calendar]) 

    potential_latest_date = data_loader.get_last_valid_trading_date()
    if potential_latest_date is None:
        logger.error("无法获取最新交易日期，无法执行修复")
        return deleted_count, problem_stocks
    potential_latest_date_ts = pd.Timestamp(potential_latest_date).normalize()

    today = pd.Timestamp(datetime.now().date()).normalize()
    # 找出日历中小于等于今天的日期
    valid_calendar_dates = [d for d in trading_calendar if d <= today] 
    if not valid_calendar_dates:
         logger.error("交易日历中未找到今天或之前的有效日期")
         return deleted_count, problem_stocks
    # 取其中的最大者作为实际的最新交易日
    actual_latest_trading_date = max(valid_calendar_dates) 

    # 如果DataLoader的结果与日历核对结果不同，则打印警告
    if potential_latest_date_ts != actual_latest_trading_date:
        logger.warning(f"DataLoader报告的最新交易日 ({potential_latest_date_ts.date()}) 与日历不符，使用日历确认的最新交易日 ({actual_latest_trading_date.date()}) 进行修复")

    # 使用核对后的日期作为结束日期
    end_date = actual_latest_trading_date.strftime('%Y%m%d') 
    start_date = "20100101"  # 设置足够早的开始日期以获取完整历史
    logger.info(f"将修复并获取数据至 (已核对日历): {end_date}")
    # --- End of refinement ---
        
    # 使用小批量处理来避免并发问题
    batch_size = 50  # 对于修复，使用50个股票一批处理
    batches = [problem_stocks[i:i+batch_size] for i in range(0, len(problem_stocks), batch_size)]
    
    for batch in tqdm(batches, desc="修复股票数据"):
        try:
            retries = 3
            batch_data = None
            
            # 添加重试机制
            for attempt in range(retries):
                try:
                    # 获取批量数据
                    batch_data = data_loader.get_daily_data_batch(batch, start=start_date, end=end_date, verbose=verbose)
                    break
                except Exception as e:
                    if attempt < retries - 1:
                        logger.warning(f"批次 {batch} 第 {attempt+1} 次获取失败: {e}, 正在重试...")
                        time.sleep(3 * (attempt + 1))  # 指数退避
                    else:
                        logger.error(f"批次 {batch} 在 {retries} 次尝试后获取失败: {e}")
                        batch_data = {}  # 空字典表示获取失败
            
            # 处理每只股票的数据
            for stock_code in batch:
                try:
                    # 如果批量获取失败或数据为空，尝试单独获取
                    if stock_code not in batch_data or batch_data[stock_code] is None or batch_data[stock_code].empty:
                        logger.warning(f"批量获取 {stock_code} 数据失败，尝试单独获取...")
                        single_data = None
                        for attempt in range(retries):
                            try:
                                single_data = data_loader.get_daily_data(stock_code, start=start_date, end=end_date, verbose=True)
                                break
                            except Exception as e:
                                if attempt < retries - 1:
                                    logger.warning(f"股票 {stock_code} 第 {attempt+1} 次获取失败: {e}, 正在重试...")
                                    time.sleep(3 * (attempt + 1))
                                else:
                                    logger.error(f"股票 {stock_code} 在 {retries} 次尝试后获取失败: {e}")
                        
                        if single_data is None or single_data.empty:
                            logger.error(f"股票 {stock_code} 单独获取数据失败")
                            error_stocks.append(stock_code)
                            continue
                        
                        new_data = single_data
                    else:
                        new_data = batch_data[stock_code]
                        
                    # 数据检查和处理
                    if new_data is None or new_data.empty:
                        logger.error(f"股票 {stock_code} 获取的数据为空")
                        error_stocks.append(stock_code)
                        continue
                    
                    # 检查日期有效性
                    now = datetime.now()
                    if isinstance(new_data.index, pd.DatetimeIndex):
                        future_dates = new_data.index[new_data.index > now]
                        if len(future_dates) > 0:
                            logger.warning(f"警告：股票 {stock_code} 数据包含未来日期，将被移除")
                            # 移除未来日期
                            new_data = new_data[new_data.index <= now]
                            if new_data.empty:
                                logger.error(f"股票 {stock_code} 移除未来日期后数据为空")
                                error_stocks.append(stock_code)
                                continue
                    
                    # 确保索引是datetime类型
                    if not isinstance(new_data.index, pd.DatetimeIndex):
                        try:
                            new_data.index = pd.to_datetime(new_data.index, errors='coerce')
                            # 移除无效日期
                            new_data = new_data[~new_data.index.isna()]
                            if new_data.empty:
                                logger.error(f"股票 {stock_code} 移除无效日期后数据为空")
                                error_stocks.append(stock_code)
                                continue
                        except Exception as e:
                            logger.error(f"股票 {stock_code} 转换日期索引失败: {e}")
                            error_stocks.append(stock_code)
                            continue
                    
                    # 处理并保存数据
                    try:
                        processed_data = data_processor.process_stock_data(stock_code, new_data)
                        if processed_data is not None and not processed_data.empty:
                            data_processor.save_stock_data(stock_code, processed_data)
                            
                            # 验证保存是否成功
                            pkl_file = os.path.join(processed_dir, f'{stock_code}_daily.pkl')
                            if os.path.exists(pkl_file):
                                try:
                                    verify_data = pd.read_pickle(pkl_file)
                                    if verify_data is not None and not verify_data.empty:
                                        logger.info(f"股票 {stock_code} 数据修复成功")
                                        success_stocks.append(stock_code)
                                        continue
                                except Exception as e:
                                    logger.error(f"验证修复后的股票 {stock_code} 数据时出错: {e}")
                            
                            logger.error(f"股票 {stock_code} 数据保存后验证失败")
                            error_stocks.append(stock_code)
                        else:
                            logger.error(f"股票 {stock_code} 处理后数据为空")
                            error_stocks.append(stock_code)
                    except Exception as e:
                        logger.error(f"处理和保存股票 {stock_code} 数据时出错: {e}")
                        error_stocks.append(stock_code)
                        
                except Exception as e:
                    logger.error(f"修复股票 {stock_code} 时出错: {e}")
                    error_stocks.append(stock_code)
            
            # 添加短暂延迟，避免API限流
            time.sleep(2)
            
        except Exception as e:
            logger.error(f"处理批次 {batch} 时出错: {e}")
            error_stocks.extend(batch)
    
    # 输出修复结果统计
    logger.info("\n修复完成统计:")
    logger.info(f"成功修复: {len(success_stocks)} 只股票")
    if success_stocks:
        logger.info(f"成功列表: {', '.join(success_stocks)}")
    
    logger.info(f"修复失败: {len(error_stocks)} 只股票")
    if error_stocks:
        logger.info(f"失败列表: {', '.join(error_stocks)}")
    
    return len(success_stocks), list(set(error_stocks))

# --- 修改主程序入口 --- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='更新或获取股票数据')
    # 使用 mode 参数统一控制
    parser.add_argument('--mode', 
                        choices=['history', 'realtime', 'update', 'verify', 'fix-dates', 'fix-all', 'fix-stocks', 'daily-basic', 'tushare-daily'], 
                        default='update',
                        help='''选择运行模式: 
                        history: 强制执行完整的历史数据更新流程; 
                        realtime: 获取当前实时行情快照并存为CSV; 
                        update (默认): 智能更新，优先快照追加，对复权变化股票执行历史更新; 
                        verify: 验证历史数据完整性; 
                        fix-dates: 修复历史数据中的未来日期; 
                        fix-all: 全面修复历史数据问题;
                        fix-stocks: 修复指定的有问题股票数据;
                        daily-basic: 获取并合并 TuShare daily_basic 全量字段（start=end 时按交易日一次批量获取）;
                        tushare-daily: 通过 TuShareDataManager 抓取日线并直接合并到 PKL''')
    parser.add_argument('--stocks', nargs='+', help='指定要处理的股票代码列表 (用于 history、update 和 fix-stocks 模式)')
    parser.add_argument('--verbose', '-v', action='store_true', help='显示详细日志 (DEBUG 级别)')
    parser.add_argument('--start-date', help='起始日期 YYYYMMDD (daily-basic 或 tushare-daily 模式可选)')
    parser.add_argument('--end-date', help='结束日期 YYYYMMDD (daily-basic 或 tushare-daily 模式可选)')
    args = parser.parse_args()
    
    config = Config()
    logger = setup_logger(verbose=args.verbose)
    
    try:
        # ---- 通用初始化 ----
        data_loader = DataLoader(config, logger=logger)
        data_processor = DataProcessor(config.DATA_PATH)
        processed_dir = os.path.join(config.DATA_PATH, 'processed')
        if not os.path.exists(processed_dir): os.makedirs(processed_dir)

        # ---- 模式选择 ----
        # 添加新的 fix-stocks 模式
        if args.mode == 'fix-stocks':
            if not args.stocks:
                logger.error("使用 fix-stocks 模式必须通过 --stocks 参数指定要修复的股票代码")
                sys.exit(1)
                
            logger.info(f"运行模式：修复指定的有问题股票数据: {args.stocks}")
            success_count, error_stocks = fix_problematic_stocks(config, args.stocks, logger, verbose=args.verbose)
            
            if error_stocks:
                logger.warning(f"部分股票修复失败 ({len(error_stocks)}/{len(args.stocks)})，请查看日志了解详情")
            else:
                logger.info("所有指定股票均已成功修复")
                
            # 保存时间戳
            save_timestamp()
            
        elif args.mode == 'daily-basic':
            # 若指定单日，则走批量按交易日一次获取，提高效率
            if args.start_date and args.end_date and args.start_date == args.end_date:
                logger.info("运行模式：单日批量 daily_basic 合并")
                success_count, failed_codes = update_daily_basic_by_date(config, logger, trade_date=args.start_date, stocks=args.stocks)
            else:
                logger.info("运行模式：合并 TuShare daily_basic 全量字段")
                success_count, failed_codes = update_daily_basic_for_all(config, logger, start_date=args.start_date, end_date=args.end_date, stocks=args.stocks)
            if failed_codes:
                logger.warning(f"daily_basic 合并失败 {len(failed_codes)} 只，示例: {failed_codes[:5]}")
            else:
                logger.info("daily_basic 合并全部成功")
            save_timestamp()

        elif args.mode == 'tushare-daily':
            logger.info("运行模式：TuShare 日线（前复权）合并到 PKL")
            success_count, failed_codes = update_tushare_daily_to_pkl(config, logger, start_date=args.start_date, end_date=args.end_date, stocks=args.stocks, verbose=args.verbose)
            if failed_codes:
                logger.warning(f"TuShare 日线合并失败 {len(failed_codes)} 只，示例: {failed_codes[:5]}")
            else:
                logger.info("TuShare 日线合并全部成功")
            save_timestamp()

        elif args.mode == 'realtime':
            logger.info("运行模式：获取实时行情快照 (存CSV)")
            fetch_and_save_realtime_snapshot(config, logger)
            
        elif args.mode == 'history':
            logger.info("运行模式：强制历史数据更新")
            logger.info("首先全面检查并修复数据问题...")
            fix_all_data_issues(config, logger)
            logger.info("开始强制更新历史股票数据...")
            update_stock_data(config, data_loader, data_processor, logger, verbose=args.verbose, 
                              stocks_to_process=args.stocks, force_full_history=True)
            logger.info("强制历史数据更新完成，记录运行时间戳")
            save_timestamp() 

        elif args.mode == 'update':
            logger.info("运行模式：智能更新 (快照优先 + 复权检查)")

            # 0. 先修复数据问题
            logger.info("首先全面检查并修复数据问题...")
            fix_all_data_issues(config, logger)

            # --- 新增：始终打印全局日期统计 ---
            logger.info("正在检查当前数据文件的日期分布...")
            # 调用 get_last_trading_date 主要为了打印统计信息
            # 返回值在这里可能不直接使用，但后续逻辑可能会再次调用它
            get_last_trading_date(processed_dir)
            logger.info("日期分布检查完成。")
            # --- 结束新增 ---

            # --- 修改：总是执行快照获取和对比流程 ---
            # 3. 尝试快照更新流程 (现在是默认流程)
            logger.info("总是先获取快照，通过对比决定更新策略")
            try:
                snapshot_df = ak.stock_zh_a_spot_em()
                if snapshot_df is None or snapshot_df.empty:
                    raise ValueError("未能获取到实时行情快照")
                        
                # 数据清洗和预处理
                cols_to_numeric = ['最新价', '昨收', '成交量', '成交额', '今开', '最高', '最低', '总市值', '流通市值'] # 需要用于比较和保存的列
                for col in cols_to_numeric:
                     if col in snapshot_df.columns:
                         snapshot_df[col] = pd.to_numeric(snapshot_df[col], errors='coerce')
                     else:
                         raise ValueError(f"快照数据缺少关键列: {col}")
                snapshot_df.dropna(subset=['代码', '昨收', '最新价'], inplace=True) # 移除关键信息缺失的行
                snapshot_df['代码'] = snapshot_df['代码'].astype(str) # 确保代码是字符串
                     
                logger.info(f"获取到 {len(snapshot_df)} 条有效快照记录")

                # --- 修改：将 snapshot_df_indexed 的定义移到这里 ---
                snapshot_df_indexed = snapshot_df.set_index('代码')
                # --- 结束修改 ---

                # --- 增加调试日志 ---
                logger.debug(f"检查本地文件目录: processed_dir = {processed_dir}")
                # --- 结束新增 ---

                # 获取本地已有的股票列表
                local_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
                local_stock_codes = [f.replace('_daily.pkl', '') for f in local_files]
                logger.info(f"本地共有 {len(local_stock_codes)} 个PKL文件")

                # --- 增加调试日志 ---
                logger.debug(f"从文件名提取的本地代码列表 (前20): {local_stock_codes[:20]}{'...' if len(local_stock_codes)>20 else ''}")
                local_codes_set = set(local_stock_codes)
                logger.debug(f"创建的本地代码集合大小: {len(local_codes_set)}")
                # 现在可以安全地使用 snapshot_df_indexed 了
                snapshot_codes_set = set(snapshot_df_indexed.index)
                logger.debug(f"快照代码集合大小: {len(snapshot_codes_set)}")
                # --- 结束新增 ---

                # --- 新增：识别新股 ---
                # snapshot_codes_set = set(snapshot_df.index) # 移到下面日志后
                # local_codes_set = set(local_stock_codes)    # 移到下面日志后
                new_stock_codes = list(snapshot_codes_set - local_codes_set)
                if new_stock_codes:
                    logger.info(f"发现 {len(new_stock_codes)} 只新股票 (不在本地): {new_stock_codes[:10]}{'...' if len(new_stock_codes)>10 else ''}")
                    # --- 增加调试日志 ---
                    logger.debug(f"新股数量计算: 快照数 {len(snapshot_codes_set)} - 本地数 {len(local_codes_set)} = 差异数 {len(new_stock_codes)}")
                    # --- 结束新增 ---
                # --- 结束新增 ---

                stocks_to_update_via_snapshot = []
                stocks_to_update_via_history = [] # 记录所有需要历史更新的股票（原因不限）
                stocks_needing_full_history_rewrite = [] # 单独记录因价格不匹配需要强制重写的
                # snapshot_df_indexed = snapshot_df.set_index('代码') # <<<--- 删除或注释掉这行
                today_dt = pd.Timestamp(datetime.now().date())

                # --- 重新添加缺失的日期获取逻辑 ---
                last_valid_trading_date = data_loader.get_last_valid_trading_date()
                if last_valid_trading_date is None:
                    raise ValueError("无法获取最后有效交易日，无法执行更新")
                last_valid_trading_date_ts = pd.Timestamp(last_valid_trading_date)
                
                trading_calendar = data_loader.get_trading_calendar()
                if trading_calendar is None:
                    raise ValueError("无法获取交易日历，无法执行更新")
                trading_calendar = sorted([pd.Timestamp(d) for d in trading_calendar])
                
                try:
                    latest_date_in_calendar = last_valid_trading_date_ts
                    if latest_date_in_calendar not in trading_calendar:
                        latest_date_in_calendar = trading_calendar[-1]
                        logger.warning(f"最新有效交易日 {last_valid_trading_date_ts.date()} 不在日历中? 使用日历最后一天 {latest_date_in_calendar.date()} 作为基准")
                    latest_date_index = trading_calendar.index(latest_date_in_calendar)
                    if latest_date_index == 0:
                        raise ValueError("无法找到上一个交易日 (当前已是日历首日)")
                    actual_previous_trading_date_ts = trading_calendar[latest_date_index - 1]
                    logger.info(f"用于对比'昨收'的PKL日期将是: {actual_previous_trading_date_ts.date()}")
                except (ValueError, IndexError) as e:
                    logger.error(f"在交易日历中查找上一个交易日时出错: {e}")
                    raise ValueError("无法确定用于对比的上一个交易日")
                # --- 结束添加 ---

                # 4. 对比昨收，分类股票 (处理停牌情况)
                for stock_code in tqdm(local_stock_codes, desc="检查昨收差异"):
                    if stock_code not in snapshot_df_indexed.index:
                         logger.debug(f"股票 {stock_code} 不在当前快照中，跳过")
                         continue

                    try:
                        pkl_file_path = os.path.join(processed_dir, f'{stock_code}_daily.pkl')
                        if not os.path.exists(pkl_file_path):
                            logger.warning(f"股票 {stock_code} 本地 PKL 文件不存在，标记为历史更新 (强制)")
                            stocks_to_update_via_history.append(stock_code)
                            stocks_needing_full_history_rewrite.append(stock_code) # 不存在文件视为需重写
                            continue

                        old_df = pd.read_pickle(pkl_file_path)
                        if old_df is None or old_df.empty:
                            logger.warning(f"股票 {stock_code} 本地PKL为空，标记为历史更新 (强制)")
                            stocks_to_update_via_history.append(stock_code)
                            stocks_needing_full_history_rewrite.append(stock_code) # 空文件视为需重写
                            continue

                        if not isinstance(old_df.index, pd.DatetimeIndex):
                            try:
                                old_df.index = pd.to_datetime(old_df.index, errors='coerce')
                                old_df = old_df[~old_df.index.isna()] # 移除转换失败的行
                                if old_df.empty:
                                    raise ValueError("转换日期后为空")
                            except Exception as e:
                                logger.warning(f"股票 {stock_code} PKL日期转换失败或为空: {e}，标记历史更新 (强制)")
                                stocks_to_update_via_history.append(stock_code)
                                stocks_needing_full_history_rewrite.append(stock_code) # 转换失败视为需重写
                                continue
                        old_df = old_df.sort_index() # 确保索引排序

                        # 获取 PKL 文件中的最新日期
                        latest_pkl_date = old_df.index.max()

                        if pd.isna(latest_pkl_date):
                            logger.warning(f"股票 {stock_code} 本地PKL中找不到有效日期，标记为历史更新 (强制)")
                            stocks_to_update_via_history.append(stock_code)
                            stocks_needing_full_history_rewrite.append(stock_code) # 无有效日期视为需重写
                            continue

                        # --- 核心逻辑修改 ---
                        # last_valid_trading_date_ts 是脚本运行时确定的最新交易日 (例如周五)

                        if latest_pkl_date == last_valid_trading_date_ts:
                            # 情况1：本地数据已是最新交易日 (例如，本地是周五，运行时也是周五或周末)
                            # 此时不需要比较"昨收"，因为快照的昨收是周四的。
                            # 该股票被认为是正常的，可以尝试用快照追加/覆盖当天数据 (如果当天是交易日且已收盘)
                            # 在周末运行时，此股票不需要任何操作，加入快照列表让后续逻辑判断即可
                            logger.debug(f"股票 {stock_code}: PKL数据已是最新交易日 ({latest_pkl_date.date()})，跳过昨收对比，标记为快照更新候选")
                            stocks_to_update_via_snapshot.append(stock_code)

                        elif latest_pkl_date < last_valid_trading_date_ts:
                            # 情况2：本地数据落后于最新交易日 (例如，本地是周四或更早)
                            # 此时需要比较 本地最后一日的收盘价 与 快照的昨收价
                            pkl_close_on_latest_date = old_df.loc[latest_pkl_date, '收盘']
                            snapshot_prev_close = snapshot_df_indexed.loc[stock_code, '昨收']
                            comparison_date_str = latest_pkl_date.strftime('%Y-%m-%d')

                            if pd.isna(pkl_close_on_latest_date) or pd.isna(snapshot_prev_close):
                                logger.warning(f"股票 {stock_code}: 比较过时数据时发现NaN值 (PKL {comparison_date_str}: {pkl_close_on_latest_date}, 快照昨收: {snapshot_prev_close})，标记为历史更新 (强制)")
                                stocks_to_update_via_history.append(stock_code)
                                stocks_needing_full_history_rewrite.append(stock_code) # 无法比较视为需重写
                            elif abs(pkl_close_on_latest_date - snapshot_prev_close) > 0.01:
                                # 价格不匹配说明发生了复权调整或数据修正
                                # 每天更新的情况下，昨收应该严格等于前一日收盘价
                                price_diff_ratio = abs(pkl_close_on_latest_date - snapshot_prev_close) / pkl_close_on_latest_date
                                
                                if latest_pkl_date == actual_previous_trading_date_ts:
                                    # 本地数据正好是上一个交易日，但价格不匹配
                                    # 说明发生了复权调整或价格修正，需要重新获取历史数据以保持一致性
                                    logger.info(f"股票 {stock_code}: 上一交易日收盘价与快照昨收不匹配 (PKL {comparison_date_str}: {pkl_close_on_latest_date}, 快照昨收: {snapshot_prev_close}, 差异: {price_diff_ratio:.2%})，可能发生复权调整或价格修正，标记为强制重写以保持数据一致性")
                                    stocks_needing_full_history_rewrite.append(stock_code)
                                    stocks_to_update_via_history.append(stock_code)
                                else:
                                    # 本地数据早于上一个交易日，价格不匹配更可能是复权问题
                                    logger.info(f"股票 {stock_code}: 过时数据收盘价与快照昨收不匹配 (PKL {comparison_date_str}: {pkl_close_on_latest_date}, 快照昨收: {snapshot_prev_close}, 差异: {price_diff_ratio:.2%})，标记强制重写 (可能因复权/停牌)")
                                    stocks_needing_full_history_rewrite.append(stock_code)
                                    stocks_to_update_via_history.append(stock_code)
                            else:
                                # 价格匹配，但数据仍然是旧的，需要普通的历史更新来获取缺失的日期
                                # logger.info(f"股票 {stock_code}: PKL数据过时 ({comparison_date_str}) 但与快照昨收一致，标记为普通历史更新")
                                # stocks_to_update_via_history.append(stock_code) # <<< PROBLEM HERE?
                                # 注意：这里不加入 stocks_needing_full_history_rewrite
                                # --- 修改逻辑：检查是否正好是上一个交易日 ---
                                if latest_pkl_date == actual_previous_trading_date_ts:
                                    logger.debug(f"股票 {stock_code}: PKL数据为上一交易日 ({latest_pkl_date.date()}) 且与快照昨收一致，标记为快照更新") # INFO -> DEBUG
                                    stocks_to_update_via_snapshot.append(stock_code) # 加入快照更新列表
                                else:
                                    # 数据比上一个交易日更旧，需要历史更新
                                    logger.debug(f"股票 {stock_code}: PKL数据过时 ({comparison_date_str}) 且早于上一交易日 ({actual_previous_trading_date_ts.date()})，标记为普通历史更新") # INFO -> DEBUG
                                    stocks_to_update_via_history.append(stock_code) # 加入历史更新列表
                                # --- 结束修改 ---

                        else: # latest_pkl_date > last_valid_trading_date_ts
                            # 情况3：本地数据日期比最新交易日还晚 (理论上不应发生，除非有未来数据或BUG)
                            logger.error(f"股票 {stock_code}: PKL日期 ({latest_pkl_date.date()}) 晚于最新交易日 ({last_valid_trading_date_ts.date()})? 标记历史更新 (强制)")
                            stocks_to_update_via_history.append(stock_code)
                            stocks_needing_full_history_rewrite.append(stock_code) # 异常情况视为需重写
                        # --- 核心逻辑修改结束 ---

                    except KeyError as ke:
                         logger.error(f"检查股票 {stock_code} 昨收时发生KeyError (列名'{ke}'不存在?): 跳过该股票，标记历史更新 (强制)")
                         stocks_to_update_via_history.append(stock_code) # 出错也进历史更新
                         stocks_needing_full_history_rewrite.append(stock_code) # 出错视为需重写
                    except Exception as e:
                        logger.error(f"检查股票 {stock_code} 昨收时出错: {e}，标记为历史更新 (强制)")
                        stocks_to_update_via_history.append(stock_code) # 出错也进历史更新
                        stocks_needing_full_history_rewrite.append(stock_code) # 出错视为需重写

                logger.info(f"检查完成：{len(stocks_to_update_via_snapshot)} 只本地股票尝试快照更新，{len(set(stocks_to_update_via_history))} 只本地股票标记历史更新（其中 {len(set(stocks_needing_full_history_rewrite))} 只强制重写）") # 更新日志描述，使用 set 去重计数

                # 5. 执行快照更新 (只针对收盘价匹配的本地股票)
                # 传递 last_valid_trading_date_ts 而不是 actual_previous_trading_date_ts
                _, snapshot_errors = update_stocks_via_snapshot(stocks_to_update_via_snapshot, snapshot_df, processed_dir, data_processor, logger, last_valid_trading_date_ts)
                # 将快照更新失败的股票也加入历史更新列表
                if snapshot_errors:
                    logger.warning(f"有 {len(snapshot_errors)} 只股票快照更新失败，将尝试历史更新")
                    stocks_to_update_via_history.extend(snapshot_errors)

                # 6. 执行历史更新和强制修复
                # 确保列表唯一性
                stocks_to_update_via_history = list(set(stocks_to_update_via_history))
                stocks_needing_full_history_rewrite = list(set(stocks_needing_full_history_rewrite)) # 理论上应唯一，保险起见

                # --- 修改：合并需要强制修复/获取完整历史的列表 ---
                stocks_needing_full_fix = list(set(stocks_needing_full_history_rewrite + new_stock_codes))
                # --- 结束修改 ---

                # 6.1 处理所有需要强制修复/获取完整历史的股票 (价格不匹配 + 新股)
                fix_success = True # 假设成功
                if stocks_needing_full_fix:
                    logger.info(f"开始对 {len(stocks_needing_full_fix)} 只股票执行强制历史修复/获取流程 (含新股)...") # 更新日志
                    # 调用 fix_problematic_stocks 函数
                    success_count, error_stocks = fix_problematic_stocks(config, stocks_needing_full_fix, logger, verbose=args.verbose)
                    if error_stocks:
                        logger.error(f"强制历史修复/获取流程中出现失败，失败列表: {error_stocks}")
                        fix_success = False # 标记修复失败
                    else:
                        logger.info("强制历史修复/获取流程成功完成")

                # 6.2 计算其他需要普通历史更新的股票
                # 这些是标记了 history 但不需要 full_fix 的 (通常是快照失败的)
                other_history_updates = list(set(stocks_to_update_via_history) - set(stocks_needing_full_fix)) # 从 history 列表中排除掉已经强制处理的

                # 6.3 执行普通的历史更新 (如果列表不为空)
                update_success = True # 假设成功
                if other_history_updates:
                    logger.info(f"开始对另外 {len(other_history_updates)} 只标记的股票执行普通历史更新流程...")
                    # 调用 update_stock_data 函数 (不再需要 force_rewrite 参数)
                    update_success, _, _ = update_stock_data(config, data_loader, data_processor, logger,
                                                             verbose=args.verbose,
                                                             stocks_to_process=other_history_updates, # 只传递需要普通更新的股票
                                                             force_full_history=False)
                    if not update_success:
                        logger.error("普通历史更新流程中出现失败")
                elif not stocks_needing_full_history_rewrite: # 如果强制和普通列表都为空
                    logger.info("没有需要执行历史更新或修复的股票")

                # 只有当强制修复和普通更新都成功时才认为是完全成功
                if fix_success and update_success:
                     logger.info("智能更新流程结束，记录运行时间戳")
                     save_timestamp()
                else:
                     logger.error("智能更新流程中存在失败，未保存本次运行时间戳")

            except Exception as e:
                logger.error(f"尝试快照更新流程时发生顶层错误: {e}")
                logger.error("建议运行 --mode history 进行完整更新")
        
        elif args.mode == 'verify':
            logger.info("运行模式：验证历史数据")
            logger.info("首先全面检查并修复数据问题...")
            fix_all_data_issues(config, logger)
            logger.info("开始验证现有股票数据...")
            verify_all_stocks_data(config, logger)

        elif args.mode == 'fix-dates':
            logger.info("运行模式：修复未来日期")
            fix_stock_future_dates(config, logger)
            
        elif args.mode == 'fix-all':
            logger.info("运行模式：全面修复数据问题")
            fix_all_data_issues(config, logger)
            
        # 结束时打印 DataLoader 统计 (如果适用)
        if hasattr(data_loader, 'print_warning_stats'):
            data_loader.print_warning_stats()
            
    except Exception as e:
        logger.exception(f"程序执行出错: {e}") # 使用 logger.exception 记录堆栈信息
