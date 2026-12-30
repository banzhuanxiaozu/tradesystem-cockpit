#!/usr/bin/env python
# coding: utf-8
"""
TuShare-based financial statement fetcher for A-share stocks.

This script downloads income (profit), balance-sheet, and cash-flow statements
via TuShare Pro, stores per-stock CSV files, and maintains consolidated CSVs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
from tqdm import tqdm

# Resolve project paths early so we can import the local tushare helper.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from tushare import get_third_party_tushare
from tushare.market_data.tushare_data_manager import TushareSettings

DATA_BASE_DIR = os.path.join(BASE_DIR, 'data')
LOGS_PATH = os.path.join(BASE_DIR, 'logs')
os.makedirs(DATA_BASE_DIR, exist_ok=True)
os.makedirs(LOGS_PATH, exist_ok=True)

STATEMENT_FILE_EXTENSION = '.csv'
DEFAULT_TUSHARE_LIMIT = 5000

LOG_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, handlers=[logging.StreamHandler()])

ts_module = get_third_party_tushare()


@dataclass(frozen=True)
class StatementConfig:
    key: str
    name: str
    subdir: str
    pro_method: str
    metadata_filename: str
    failed_filename: str
    consolidated_filename: str
    log_filename: str
    api_limit: int = DEFAULT_TUSHARE_LIMIT
    api_extra_params: Dict[str, Any] = field(default_factory=dict)


STATEMENT_CONFIGS: Dict[str, StatementConfig] = {
    'profit': StatementConfig(
        key='profit',
        name='利润表',
        subdir='profit_sheet',
        pro_method='income',
        metadata_filename='profit_sheet_metadata.json',
        failed_filename='profit_sheet_failed_stocks.json',
        consolidated_filename='all_profit_sheet_data.csv',
        log_filename='profit_sheet_data.log',
    ),
    'balance': StatementConfig(
        key='balance',
        name='资产负债表',
        subdir='balance_sheet',
        pro_method='balancesheet',
        metadata_filename='balance_sheet_metadata.json',
        failed_filename='balance_sheet_failed_stocks.json',
        consolidated_filename='all_balance_sheet_data.csv',
        log_filename='balance_sheet_data.log',
    ),
    'cashflow': StatementConfig(
        key='cashflow',
        name='现金流量表',
        subdir='cashflow_sheet',
        pro_method='cashflow',
        metadata_filename='cashflow_sheet_metadata.json',
        failed_filename='cashflow_sheet_failed_stocks.json',
        consolidated_filename='all_cashflow_sheet_data.csv',
        log_filename='cashflow_sheet_data.log',
    ),
}

DEFAULT_STATEMENTS = list(STATEMENT_CONFIGS.keys())


def _symbol_to_ts_code(symbol: str) -> str:
    """Convert six-digit numeric symbol to TuShare ts_code."""
    symbol = str(symbol).zfill(6)
    if symbol.startswith('6'):
        return f"{symbol}.SH"
    if symbol.startswith(('4', '8', '9')):
        return f"{symbol}.BJ"
    return f"{symbol}.SZ"


def get_statement_logger(config: StatementConfig) -> logging.Logger:
    logger_name = f"{__name__}.{config.key}"
    statement_logger = logging.getLogger(logger_name)
    expected_log_path = os.path.join(LOGS_PATH, config.log_filename)

    has_file_handler = any(
        isinstance(handler, logging.FileHandler)
        and getattr(handler, 'baseFilename', None) == expected_log_path
        for handler in statement_logger.handlers
    )
    if not has_file_handler:
        file_handler = logging.FileHandler(expected_log_path, encoding='utf-8')
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        statement_logger.addHandler(file_handler)

    statement_logger.propagate = True
    return statement_logger


class FinancialStatementFetcher:
    """Fetch and persist financial statements for the configured statement type."""

    def __init__(
        self,
        config: StatementConfig,
        pro_client: Any,
        max_workers: int = 5,
        retry_times: int = 3,
        api_min_interval: float = 0.25,
    ) -> None:
        self.config = config
        self.pro = pro_client
        self.max_workers = max_workers
        self.retry_times = retry_times
        self.api_min_interval = max(api_min_interval, 0.0)
        self.failed_stocks: List[Dict[str, str]] = []
        self.all_statements: Dict[str, pd.DataFrame] = {}
        self.file_extension = STATEMENT_FILE_EXTENSION

        self.data_path = os.path.join(DATA_BASE_DIR, self.config.subdir)
        os.makedirs(self.data_path, exist_ok=True)

        self.metadata_file = os.path.join(self.data_path, self.config.metadata_filename)
        self.failed_file = os.path.join(self.data_path, self.config.failed_filename)
        self.consolidated_file = os.path.join(self.data_path, self.config.consolidated_filename)

        self.logger = get_statement_logger(self.config)

        self._rate_lock = threading.Lock()
        self._next_api_time = 0.0

    def _wait_for_slot(self) -> None:
        if self.api_min_interval <= 0:
            return
        while True:
            with self._rate_lock:
                now = time.monotonic()
                if now >= self._next_api_time:
                    self._next_api_time = now + self.api_min_interval
                    return
                delay = self._next_api_time - now
            time.sleep(min(delay, 0.5))

    def get_stock_list(self) -> pd.DataFrame:
        """Retrieve active A-share stock list via TuShare."""
        try:
            self.logger.info("正在通过 TuShare 获取A股列表...")
            fields = 'ts_code,symbol,name,market,list_date'
            stock_list = self.pro.stock_basic(exchange='', list_status='L', fields=fields)
            stock_list = stock_list.dropna(subset=['ts_code', 'symbol'])
            stock_list['symbol'] = stock_list['symbol'].astype(str).str.zfill(6)
            stock_list['ts_code'] = stock_list['ts_code'].astype(str).str.upper()
            mask = stock_list['ts_code'].str.endswith(('.SH', '.SZ', '.BJ'))
            stock_list = stock_list[mask]
            self.logger.info("获取到 %d 只A股", len(stock_list))
            return stock_list[['ts_code', 'symbol', 'name']].reset_index(drop=True)
        except Exception as exc:  # noqa: BLE001
            self.logger.error("获取A股列表失败: %s", exc)
            raise

    def _statement_file_path(self, symbol: str) -> str:
        return os.path.join(self.data_path, f"{symbol}{self.file_extension}")

    def _is_data_fresh(self, file_path: str, days: int = 1) -> bool:
        if not os.path.exists(file_path):
            return False
        try:
            mod_time = datetime.fromtimestamp(os.path.getmtime(file_path))
            return datetime.now() - mod_time < timedelta(days=days)
        except Exception:  # noqa: BLE001
            return False

    def fetch_single_stock_data(self, symbol: str, stock_name: str, ts_code: str) -> Optional[pd.DataFrame]:
        """Download one statement DataFrame for a given stock."""
        ts_code = ts_code or _symbol_to_ts_code(symbol)
        for attempt in range(self.retry_times):
            try:
                fetch_fn = getattr(self.pro, self.config.pro_method)
                params = {'ts_code': ts_code, 'limit': self.config.api_limit}
                if self.config.api_extra_params:
                    params.update(self.config.api_extra_params)

                self._wait_for_slot()
                statement_df = fetch_fn(**params)
                if statement_df is None or statement_df.empty:
                    self.logger.warning("%s (%s) 未获取到%s数据", symbol, stock_name, self.config.name)
                    return None

                metadata_values = {
                    'STOCK_CODE': symbol,
                    'STOCK_NAME': stock_name,
                    'TS_CODE': ts_code,
                    'STATEMENT_TYPE': self.config.key,
                    'UPDATE_TIME': datetime.now().isoformat(),
                }
                metadata_df = pd.DataFrame(
                    {col: [value] * len(statement_df) for col, value in metadata_values.items()}
                )

                statement_df = pd.concat([statement_df.reset_index(drop=True), metadata_df], axis=1)
                stock_file = self._statement_file_path(symbol)
                statement_df.to_csv(stock_file, index=False)

                self.logger.debug("%s (%s) %s获取成功", symbol, stock_name, self.config.name)
                return statement_df
            except Exception as exc:  # noqa: BLE001
                if attempt == self.retry_times - 1:
                    self.logger.error(
                        "%s 获取%s失败，已重试 %d 次: %s", symbol, self.config.name, self.retry_times, exc
                    )
                    self.failed_stocks.append({
                        'symbol': symbol,
                        'name': stock_name,
                        'ts_code': ts_code,
                        'error': str(exc),
                    })
                    return None
                self.logger.warning(
                    "%s 获取%s失败，正在重试 (%d/%d): %s",
                    symbol,
                    self.config.name,
                    attempt + 1,
                    self.retry_times,
                    exc,
                )
                time.sleep(0.5)
        return None

    def fetch_all_statement_data(
        self,
        stock_limit: Optional[int] = None,
        force_refresh: bool = False,
        freshness_days: int = 1,
    ) -> None:
        """Fetch statements for requested universe."""
        self.failed_stocks = []
        self.all_statements = {}
        stock_list = self.get_stock_list()
        if stock_limit is not None:
            stock_list = stock_list.head(stock_limit)
            self.logger.info("仅处理前 %d 只股票用于%s", stock_limit, self.config.name)

        if stock_list.empty:
            self.logger.warning("股票列表为空，终止%s获取", self.config.name)
            return

        stocks_to_fetch: List[Dict[str, str]] = []

        for _, row in stock_list.iterrows():
            symbol = str(row['symbol']).zfill(6)
            ts_code = row.get('ts_code') or _symbol_to_ts_code(symbol)
            stock_name = row.get('name', symbol)
            stock_file = self._statement_file_path(symbol)

            info = {'symbol': symbol, 'name': stock_name, 'ts_code': ts_code}

            if not force_refresh and self._is_data_fresh(stock_file, days=freshness_days):
                try:
                    existing_df = pd.read_csv(stock_file)
                    self.all_statements[symbol] = existing_df
                except Exception as exc:  # noqa: BLE001
                    self.logger.warning("读取本地%s失败 %s: %s，需要重新获取", self.config.name, symbol, exc)
                    stocks_to_fetch.append(info)
                continue

            stocks_to_fetch.append(info)

        self.logger.info(
            "%s: 需要更新 %d 只股票，已有 %d 只股票数据可复用",
            self.config.name,
            len(stocks_to_fetch),
            len(stock_list) - len(stocks_to_fetch),
        )

        if not stocks_to_fetch:
            self.logger.info("所有股票的%s数据均为最新", self.config.name)
            self._update_metadata()
            return

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self.fetch_single_stock_data, info['symbol'], info['name'], info['ts_code']): info
                for info in stocks_to_fetch
            }
            desc = f"获取{self.config.name}"
            with tqdm(total=len(futures), desc=desc) as progress:
                for future in as_completed(futures):
                    progress.update(1)
                    stock_info = futures[future]
                    try:
                        result = future.result()
                        if result is not None:
                            self.all_statements[stock_info['symbol']] = result
                    except Exception as exc:  # noqa: BLE001
                        self.logger.error("%s 获取%s异常: %s", stock_info['symbol'], self.config.name, exc)

        if self.failed_stocks:
            with open(self.failed_file, 'w', encoding='utf-8') as fh:
                json.dump(self.failed_stocks, fh, ensure_ascii=False, indent=2)
            self.logger.warning("共有 %d 只股票获取失败: %s", len(self.failed_stocks), self.failed_file)

        self._update_metadata()
        self.logger.info("%s 数据获取完成", self.config.name)

    def _update_metadata(self) -> None:
        metadata = {
            'statement': self.config.key,
            'statement_name': self.config.name,
            'last_update': datetime.now().isoformat(),
            'total_stocks': len([
                f for f in os.listdir(self.data_path)
                if f.endswith(self.file_extension) and f != self.config.consolidated_filename
            ]),
            'failed_stocks_count': len(self.failed_stocks),
            'data_format': 'CSV with STOCK_CODE, STOCK_NAME, TS_CODE, UPDATE_TIME, STATEMENT_TYPE columns',
        }

        with open(self.metadata_file, 'w', encoding='utf-8') as fh:
            json.dump(metadata, fh, ensure_ascii=False, indent=2)

    def load_all_statement_data(self) -> Dict[str, pd.DataFrame]:
        self.logger.info("正在加载本地%s数据...", self.config.name)

        statement_files = [
            f for f in os.listdir(self.data_path)
            if f.endswith(self.file_extension) and f != self.config.consolidated_filename
        ]
        suffix_len = len(self.file_extension)

        for filename in tqdm(statement_files, desc=f"加载{self.config.name}"):
            symbol = filename[:-suffix_len]
            file_path = os.path.join(self.data_path, filename)
            try:
                data = pd.read_csv(file_path)
                self.all_statements[symbol] = data
            except Exception as exc:  # noqa: BLE001
                self.logger.error("加载 %s 失败: %s", symbol, exc)

        self.logger.info("加载完成，共 %d 只股票", len(self.all_statements))
        return self.all_statements

    def save_consolidated_data(self) -> None:
        self.logger.info("正在保存%s合并数据...", self.config.name)

        if not self.all_statements:
            self.load_all_statement_data()

        if not self.all_statements:
            self.logger.warning("%s 无可保存的数据，跳过合并文件生成", self.config.name)
            return

        frames = [df for df in self.all_statements.values() if df is not None and not df.empty]
        if not frames:
            self.logger.warning("%s 无非空数据可用于合并文件，跳过写入", self.config.name)
            return

        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            combined_df = pd.concat(frames, ignore_index=True)
        combined_df.to_csv(self.consolidated_file, index=False)

        self.logger.info(
            "%s 合并数据已保存：%s (共 %d 只股票)",
            self.config.name,
            self.consolidated_file,
            len(self.all_statements),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='通过 TuShare 获取A股财务三大报表')
    parser.add_argument('--workers', type=int, default=5, help='最大并发线程数（TuShare 建议适度）')
    parser.add_argument('--retry', type=int, default=3, help='每只股票的重试次数')
    parser.add_argument('--statements', nargs='+', choices=DEFAULT_STATEMENTS, default=DEFAULT_STATEMENTS,
                        help='指定要获取的报表类型 (默认全部)')
    parser.add_argument('--limit', type=int, default=None, help='限制处理的股票数量，用于测试')
    parser.add_argument('--force-refresh', action='store_true', help='忽略缓存，强制重新获取')
    parser.add_argument('--freshness-days', type=int, default=1, help='缓存有效天数，默认1天')
    parser.add_argument('--consolidate', action='store_true', help='仅生成合并数据文件')
    parser.add_argument('--tushare-token', type=str, default='', help='TuShare Token，默认读取环境变量或配置文件')
    parser.add_argument('--api-interval', type=float, default=0.25, help='TuShare 接口最小调用间隔（秒）')
    return parser.parse_args()


def build_tushare_client(token: str):
    if not token:
        raise RuntimeError("未找到 TuShare Token，请通过 --tushare-token 或 TUSHARE_TOKEN 配置")
    return ts_module.pro_api(token)


def main() -> None:
    args = parse_args()
    settings = TushareSettings.from_env(token=args.tushare_token or None)
    if not settings.token:
        raise RuntimeError("未配置 TuShare Token，请设置环境变量 TUSHARE_TOKEN 或在项目根目录放置 .tushare_token")

    pro_client = build_tushare_client(settings.token)

    for statement_key in args.statements:
        config = STATEMENT_CONFIGS[statement_key]
        fetcher = FinancialStatementFetcher(
            config,
            pro_client=pro_client,
            max_workers=args.workers,
            retry_times=args.retry,
            api_min_interval=args.api_interval,
        )

        if args.consolidate:
            fetcher.save_consolidated_data()
            continue

        fetcher.fetch_all_statement_data(
            stock_limit=args.limit,
            force_refresh=args.force_refresh,
            freshness_days=args.freshness_days,
        )
        fetcher.save_consolidated_data()


if __name__ == "__main__":
    main()
