"""
TuShare A 股行情抓取与增量更新工具。

主要职责：
1. 维护全量 A 股列表。
2. 拉取/更新日线前复权数据。
3. 拉取/更新盘中分钟数据。

数据默认存储于 ``data/market_data`` 目录下的 Parquet 文件，按证券代码拆分，方便增量维护。
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .. import get_third_party_tushare

ts = get_third_party_tushare()
warnings.filterwarnings("ignore", category=FutureWarning, module="tushare")

DEFAULT_METADATA_FILENAME = "metadata.json"
DEFAULT_STOCK_LIST_FILENAME = "stock_list.parquet"


def _default_data_root() -> Path:
    """返回默认数据根目录。"""
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "data" / "market_data"


def _default_token_locations() -> List[Path]:
    """可能保存 TuShare Token 的默认路径列表。"""
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / ".tushare_token",
        root / "config" / "tushare_token.txt",
        root / "tushare.token",
        Path.home() / ".tushare_token",
    ]
    return candidates


@dataclass
class TushareSettings:
    """TuShare 数据抓取相关配置。"""

    token: str = ""
    data_root: Path = field(default_factory=_default_data_root)
    daily_dir: str = "daily"
    intraday_dir: str = "intraday"
    daily_snapshot_dir: str = "daily_snapshots"
    metadata_filename: str = DEFAULT_METADATA_FILENAME
    stock_list_filename: str = DEFAULT_STOCK_LIST_FILENAME
    log_level: int = logging.INFO
    retry_count: int = 3
    retry_pause: float = 1.5
    default_minute_freq: str = "1min"
    daily_min_interval: float = 0.2
    daily_workers: int = 3

    @classmethod
    def from_env(cls, **overrides: str) -> "TushareSettings":
        """从环境变量或默认位置加载配置。"""
        token = overrides.pop("token", None) or os.getenv("TUSHARE_TOKEN", "").strip()

        if not token:
            for candidate in _default_token_locations():
                if candidate.exists():
                    token = candidate.read_text(encoding="utf-8").strip()
                    if token:
                        break

        settings = cls(token=token, **overrides)
        return settings

    @property
    def metadata_path(self) -> Path:
        return self.data_root / self.metadata_filename

    @property
    def stock_list_path(self) -> Path:
        return self.data_root / self.stock_list_filename

    @property
    def daily_path(self) -> Path:
        return self.data_root / self.daily_dir

    @property
    def intraday_path(self) -> Path:
        return self.data_root / self.intraday_dir

    @property
    def daily_raw_path(self) -> Path:
        return self.daily_path / "daily_raw.parquet"

    @property
    def adj_factor_path(self) -> Path:
        return self.daily_path / "adj_factor.parquet"

    @property
    def daily_qfq_path(self) -> Path:
        return self.daily_path / "daily_qfq.parquet"

    @property
    def daily_snapshot_path(self) -> Path:
        return self.data_root / self.daily_snapshot_dir


class RateLimiter:
    """简单的时间间隔限流器，用于跨线程协调 TuShare 调用速率。"""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = max(min_interval, 0.0)
        self._lock = threading.Lock()
        self._next_time = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_time:
                    self._next_time = now + self.min_interval
                    return
                delay = self._next_time - now
            if delay > 0:
                time.sleep(delay)


class MetadataManager:
    """负责 metadata.json 的读写。"""

    def __init__(self, settings: TushareSettings, logger: logging.Logger) -> None:
        self.settings = settings
        self.logger = logger
        self._cache: Dict[str, Dict[str, str]] = {}

    def _ensure_defaults(self) -> None:
        data = self._cache
        data.setdefault("daily", {})
        data.setdefault("intraday", {})
        data.setdefault("stock_list", {})
        daily_summary = data.setdefault("daily_summary", {})
        daily_summary.setdefault("adj_factor_changed", [])
        daily_summary.setdefault("last_split_trade_date", None)
        adj_summary = data.setdefault("adj_factor_summary", {})
        adj_summary.setdefault("latest_factor", {})
        adj_summary.setdefault("changed_codes", [])

    def load(self) -> Dict[str, Dict[str, str]]:
        if self._cache:
            self._ensure_defaults()
            return self._cache

        path = self.settings.metadata_path
        if not path.exists():
            self._cache = {"daily": {}, "intraday": {}, "stock_list": {}}
            self._ensure_defaults()
            return self._cache

        try:
            self._cache = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            self.logger.warning("无法解析 metadata 文件 %s，重置为默认结构。错误：%s", path, exc)
            self._cache = {"daily": {}, "intraday": {}, "stock_list": {}}

        self._ensure_defaults()
        return self._cache

    def save(self) -> None:
        path = self.settings.metadata_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8")

    def update_stock_list_timestamp(self, timestamp: str) -> None:
        data = self.load()
        data.setdefault("stock_list", {})["last_updated"] = timestamp
        self.save()

    def update_daily_last_date(self, ts_code: str, trade_date: str) -> None:
        data = self.load()
        data.setdefault("daily", {})[ts_code] = trade_date
        self.save()

    def get_daily_last_trade_date(self) -> Optional[str]:
        return self.load().setdefault("daily_summary", {}).get("last_trade_date")

    def update_daily_last_trade_date(self, trade_date: str) -> None:
        data = self.load()
        data.setdefault("daily_summary", {})["last_trade_date"] = trade_date
        self.save()

    def get_adj_factor_last_date(self) -> Optional[str]:
        return (
            self.load()
            .setdefault("adj_factor_summary", {})
            .get("last_trade_date")
        )

    def update_adj_factor_last_date(self, trade_date: str) -> None:
        data = self.load()
        data.setdefault("adj_factor_summary", {})["last_trade_date"] = trade_date
        self.save()

    def update_daily_qfq_snapshot(self, trade_date: str) -> None:
        data = self.load()
        data.setdefault("daily_summary", {})["qfq_snapshot_date"] = trade_date
        self.save()

    def update_intraday_last_time(self, key: str, trade_time: str) -> None:
        data = self.load()
        data.setdefault("intraday", {})[key] = trade_time
        self.save()

    def register_latest_adj_factors(self, df: pd.DataFrame) -> List[str]:
        if df is None or df.empty:
            return []

        data = self.load()
        adj_summary = data.setdefault("adj_factor_summary", {})
        latest_map = adj_summary.setdefault("latest_factor", {})
        changed_codes = set(data.setdefault("daily_summary", {}).setdefault("adj_factor_changed", []))
        updated_codes: List[str] = []
        need_save = False

        for ts_code, group in df.groupby("ts_code"):
            group_sorted = group.sort_values("trade_date")
            latest_factor = float(group_sorted["adj_factor"].iloc[-1])
            previous = latest_map.get(ts_code)
            latest_map[ts_code] = latest_factor
            if previous is None:
                need_save = True
            if previous is not None and not math.isclose(
                previous, latest_factor, rel_tol=1e-12, abs_tol=1e-12
            ):
                if ts_code not in changed_codes:
                    changed_codes.add(ts_code)
                updated_codes.append(ts_code)
                need_save = True

        if need_save:
            sorted_codes = sorted(changed_codes)
            data["daily_summary"]["adj_factor_changed"] = sorted_codes
            data.setdefault("adj_factor_summary", {})["changed_codes"] = sorted_codes
            self.save()

        return updated_codes


class TushareDataManager:
    """TuShare 数据抓取与维护入口。"""

    def __init__(
        self,
        settings: Optional[TushareSettings] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.settings = settings or TushareSettings.from_env()

        if not self.settings.token:
            raise RuntimeError(
                "未找到 TuShare Token，请设置环境变量 TUSHARE_TOKEN 或在项目根目录放置 .tushare_token"
            )

        logging.basicConfig(level=self.settings.log_level)
        self.logger = logger or logging.getLogger(__name__)
        self.metadata = MetadataManager(self.settings, self.logger)

        # 初始化 TuShare 客户端
        ts.set_token(self.settings.token)
        self.pro = ts.pro_api(self.settings.token)

        self._ensure_directories()

    def _ensure_directories(self) -> None:
        for path in (self.settings.data_root, self.settings.daily_path, self.settings.intraday_path, self.settings.daily_snapshot_path):
            path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 基础数据
    # ------------------------------------------------------------------ #

    def fetch_stock_list(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        获取最新 A 股列表并缓存为 Parquet。

        :param force_refresh: 是否强制刷新，不考虑 metadata。
        """
        cache_path = self.settings.stock_list_path
        metadata = self.metadata.load()
        has_cache = cache_path.exists()

        if has_cache and not force_refresh:
            self.logger.info("发现缓存的股票列表：%s", cache_path)
            return pd.read_parquet(cache_path)

        self.logger.info("开始从 TuShare 拉取股票列表……")
        fields = "ts_code,symbol,name,area,industry,market,list_date,list_status,delist_date"
        df = self.pro.stock_basic(exchange="", list_status="L", fields=fields)
        self.logger.info("已获取上市股票 %d 条记录。", len(df))

        # 补充退市股票，便于历史查询
        df_delisted = self.pro.stock_basic(exchange="", list_status="D", fields=fields)
        self.logger.info("额外获取退市股票 %d 条记录。", len(df_delisted))

        combined = pd.concat([df, df_delisted], ignore_index=True)
        combined = combined.drop_duplicates(subset=["ts_code"]).reset_index(drop=True)
        combined.to_parquet(cache_path, index=False)

        timestamp = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        self.metadata.update_stock_list_timestamp(timestamp)
        return combined

    # ------------------------------------------------------------------ #
    # 日线数据
    # ------------------------------------------------------------------ #

    def update_daily_bars(
        self,
        ts_codes: Optional[Iterable[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        adj: str = "qfq",
        freq: str = "D",
    ) -> None:
        """
        基于官方建议按交易日批量拉取日线数据，并维护前复权快照。

        :param ts_codes: 参数保留，当前按交易日拉取时忽略。
        :param start_date: 起始日期 YYYYMMDD，默认使用 metadata 记录的下一交易日，若无记录则从 20100101 开始。
        :param end_date: 结束日期 YYYYMMDD，默认今日。
        :param adj: 参数保留。
        :param freq: 参数保留。
        """
        end_date = end_date or datetime.utcnow().strftime("%Y%m%d")

        effective_start = self._resolve_daily_start_date(start_date, end_date)
        trade_dates = self._list_trade_dates(effective_start, end_date)
        if not trade_dates:
            self.logger.info("日线数据已是最新，无需更新。")
            return

        self.logger.info(
            "计划拉取 %d 个交易日（%s -> %s）日线数据。",
            len(trade_dates),
            trade_dates[0],
            trade_dates[-1],
        )

        daily_frames: List[pd.DataFrame] = []
        adj_frames: List[pd.DataFrame] = []

        rate_limiter = RateLimiter(self.settings.daily_min_interval)
        workers = max(1, self.settings.daily_workers)
        self.logger.info("使用 %d 个工作线程并发拉取日线数据。", workers)

        total_days = len(trade_dates)
        processed = 0
        log_step = max(1, total_days // 200)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_date = {
                executor.submit(self._fetch_daily_adj_worker, trade_date, rate_limiter): trade_date
                for trade_date in trade_dates
            }
            for future in as_completed(future_to_date):
                trade_date = future_to_date[future]
                try:
                    daily_df, adj_df = future.result()
                except Exception as exc:  # noqa: BLE001
                    self.logger.error("交易日 %s 更新失败：%s", trade_date, exc)
                    continue

                if daily_df is not None and not daily_df.empty:
                    daily_frames.append(daily_df)
                if adj_df is not None and not adj_df.empty:
                    adj_frames.append(adj_df)

                processed += 1
                if processed % log_step == 0 or processed == total_days:
                    self.logger.info(
                        "日线下载进度：%d/%d (%.1f%%)",
                        processed,
                        total_days,
                        processed * 100 / total_days,
                    )

        if daily_frames:
            daily_new = pd.concat(daily_frames, ignore_index=True)
            self._merge_and_save_daily(daily_new)
            last_trade_date = daily_new["trade_date"].max()
            self.metadata.update_daily_last_trade_date(last_trade_date)
        else:
            self.logger.warning("未获取到任何新的日线数据。")

        if adj_frames:
            adj_new = pd.concat(adj_frames, ignore_index=True)
            merged_adj = self._merge_and_save_adj_factor(adj_new)
            last_adj_date = merged_adj["trade_date"].max()
            self.metadata.update_adj_factor_last_date(last_adj_date)
            changed_codes = self.metadata.register_latest_adj_factors(merged_adj)
            if changed_codes:
                self.logger.info("检测到复权因子变更：%s", ", ".join(changed_codes))
        else:
            self.logger.warning("未获取到任何新的复权因子数据。")

        self._build_daily_qfq_snapshot()

    def _fetch_daily_adj_worker(
        self,
        trade_date: str,
        rate_limiter: "RateLimiter",
    ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        self.logger.debug("线程开始处理交易日 %s", trade_date)
        daily_df = self._call_with_retry(
            self.pro.daily,
            trade_date=trade_date,
            rate_limiter=rate_limiter,
        )
        if daily_df is None or daily_df.empty:
            self.logger.debug("交易日 %s 无日线数据。", trade_date)
            daily_df_clean = None
        else:
            daily_df_clean = daily_df.drop_duplicates(subset=["ts_code", "trade_date"]).copy()
            daily_df_clean["trade_date"] = daily_df_clean["trade_date"].astype(str)
            self._store_daily_snapshot(daily_df_clean)

        adj_df = self._call_with_retry(
            self.pro.adj_factor,
            trade_date=trade_date,
            rate_limiter=rate_limiter,
        )
        if adj_df is None or adj_df.empty:
            adj_df_clean = None
        else:
            adj_df_clean = adj_df.drop_duplicates(subset=["ts_code", "trade_date"]).copy()
            adj_df_clean["trade_date"] = adj_df_clean["trade_date"].astype(str)

        return daily_df_clean, adj_df_clean

    def _resolve_daily_start_date(self, start_date: Optional[str], end_date: str) -> str:
        if start_date:
            return start_date
        last_trade_date = self.metadata.get_daily_last_trade_date()
        if last_trade_date:
            candidate = self._next_trade_date(last_trade_date)
            if candidate:
                return candidate if candidate <= end_date else end_date
        return "20100101"

    def _list_trade_dates(self, start_date: str, end_date: str) -> List[str]:
        if start_date > end_date:
            return []
        calendar = self._call_with_retry(
            self.pro.trade_cal,
            exchange="SSE",
            start_date=start_date,
            end_date=end_date,
        )
        if calendar is None or calendar.empty:
            return []
        calendar = calendar[calendar["is_open"] == 1]
        dates = calendar["cal_date"].astype(str).tolist()
        return sorted(dates)

    def _merge_and_save_daily(self, df: pd.DataFrame) -> None:
        df = df.copy()
        df["trade_date"] = df["trade_date"].astype(str)
        merged = self._merge_and_save_common(
            df,
            self.settings.daily_raw_path,
            unique_cols=["ts_code", "trade_date"],
            sort_cols=["trade_date", "ts_code"],
        )
        self.logger.info(
            "日线数据累计 %d 行，覆盖 %s 至 %s。",
            len(merged),
            merged["trade_date"].min(),
            merged["trade_date"].max(),
        )

    def _merge_and_save_adj_factor(self, df: pd.DataFrame) -> None:
        df = df.copy()
        df["trade_date"] = df["trade_date"].astype(str)
        merged = self._merge_and_save_common(
            df,
            self.settings.adj_factor_path,
            unique_cols=["ts_code", "trade_date"],
            sort_cols=["trade_date", "ts_code"],
        )
        self.logger.info(
            "复权因子累计 %d 行，覆盖 %s 至 %s。",
            len(merged),
            merged["trade_date"].min(),
            merged["trade_date"].max(),
        )
        return merged

    def _store_daily_snapshot(self, df: pd.DataFrame) -> None:
        if df is None or df.empty:
            return
        try:
            trade_dates = df['trade_date'].astype(str).unique()
            if len(trade_dates) != 1:
                self.logger.warning('日线快照存在多个交易日，取第一个：%s', trade_dates)
            trade_date = trade_dates[0]
            snapshot_path = self.settings.daily_snapshot_path / f'{trade_date}.parquet'
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            df_sorted = df.sort_values(['ts_code'])
            df_sorted.to_parquet(snapshot_path, index=False)
        except Exception as exc:
            self.logger.warning('写入日线快照失败：%s', exc)

    def _merge_and_save_common(
        self,
        new_df: pd.DataFrame,
        path: Path,
        unique_cols: List[str],
        sort_cols: List[str],
    ) -> pd.DataFrame:
        if path.exists():
            existing = pd.read_parquet(path)
            combined = pd.concat([existing, new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=unique_cols)
        else:
            combined = new_df
        combined = combined.sort_values(sort_cols).reset_index(drop=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(path, index=False)
        return combined

    def _build_daily_qfq_snapshot(self) -> None:
        raw_path = self.settings.daily_raw_path
        adj_path = self.settings.adj_factor_path
        if not raw_path.exists() or not adj_path.exists():
            self.logger.warning("缺少原始日线或复权因子数据，跳过前复权快照构建。")
            return

        self.logger.info("开始构建前复权日线快照……")
        raw_df = pd.read_parquet(raw_path)
        adj_df = pd.read_parquet(adj_path)
        if raw_df.empty or adj_df.empty:
            self.logger.warning("原始日线或复权因子数据为空，跳过前复权快照构建。")
            return

        adj_df = adj_df.drop_duplicates(subset=["ts_code", "trade_date"]).copy()
        raw_df = raw_df.drop_duplicates(subset=["ts_code", "trade_date"]).copy()

        merged = raw_df.merge(
            adj_df[["ts_code", "trade_date", "adj_factor"]],
            on=["ts_code", "trade_date"],
            how="left",
            validate="one_to_one",
        )

        if merged["adj_factor"].isna().any():
            missing = merged[merged["adj_factor"].isna()][["ts_code", "trade_date"]]
            self.logger.warning(
                "存在缺失复权因子记录 %d 条，将使用 1 作为默认值。", len(missing)
            )
            merged["adj_factor"].fillna(1.0, inplace=True)

        latest_factor = (
            adj_df.sort_values("trade_date")
            .groupby("ts_code")["adj_factor"]
            .last()
        )
        merged["adj_factor_latest"] = merged["ts_code"].map(latest_factor)
        merged["adj_factor_latest"].fillna(merged["adj_factor"], inplace=True)

        for column in ("open", "high", "low", "close", "pre_close"):
            if column in merged.columns:
                merged[f"{column}_qfq"] = (
                    merged[column] * merged["adj_factor"] / merged["adj_factor_latest"]
                )

        merged.to_parquet(self.settings.daily_qfq_path, index=False)
        snapshot_date = merged["trade_date"].max()
        self.metadata.update_daily_qfq_snapshot(snapshot_date)
        self.logger.info(
            "前复权快照已更新至 %s，累计 %d 行。",
            snapshot_date,
            len(merged),
        )

    # ------------------------------------------------------------------ #
    # 分钟数据
    # ------------------------------------------------------------------ #

    def update_intraday_bars(
        self,
        ts_codes: Optional[Iterable[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        freq: str = "1min",
        adj: str = "qfq",
    ) -> None:
        """
        更新指定证券的分钟级数据。

        :param ts_codes: 证券代码列表，默认全部 A 股。
        :param start: 起始时间 YYYYMMDD 或 YYYYMMDD HH:MM:SS。
        :param end: 结束时间，默认当前时间。
        :param freq: 周期（1min/5min/15min/30min/60min）。
        :param adj: 复权方式。
        """
        ts_codes = list(ts_codes) if ts_codes else self.fetch_stock_list()["ts_code"].tolist()
        if not ts_codes:
            self.logger.warning("股票列表为空，跳过分钟数据更新。")
            return

        end = end or datetime.utcnow().strftime("%Y%m%d %H:%M:%S")
        metadata = self.metadata.load().get("intraday", {})

        for ts_code in ts_codes:
            cache_key = self._intraday_metadata_key(ts_code, freq)
            last_time = metadata.get(cache_key)

            effective_start = start or self._next_intraday_timestamp(last_time)
            self._fetch_and_store_intraday(
                ts_code=ts_code,
                start=effective_start,
                end=end,
                freq=freq,
                adj=adj,
                cache_key=cache_key,
            )

    def _fetch_and_store_intraday(
        self,
        ts_code: str,
        start: Optional[str],
        end: str,
        freq: str,
        adj: str,
        cache_key: str,
    ) -> None:
        path = self.settings.intraday_path / f"{ts_code}_{freq}.parquet"
        if path.exists() and not start:
            existing = pd.read_parquet(path)
            max_time = existing["trade_time"].max()
            start = self._next_intraday_timestamp(max_time)

        self.logger.info(
            "更新分钟数据：%s freq=%s start=%s end=%s",
            ts_code,
            freq,
            start,
            end,
        )

        df = self._call_with_retry(
            ts.pro_bar,
            ts_code=ts_code,
            start_date=start,
            end_date=end,
            adj=adj,
            freq=freq,
            asset="E",
        )

        if df is None or df.empty:
            self.logger.debug("分钟数据为空：%s", ts_code)
            return

        df = df.sort_values("trade_time")

        if path.exists():
            existing = pd.read_parquet(path)
            combined = pd.concat([existing, df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["trade_time"]).sort_values("trade_time")
        else:
            combined = df

        combined.to_parquet(path, index=False)
        last_trade_time = combined["trade_time"].max()
        self.metadata.update_intraday_last_time(cache_key, last_trade_time)

    # ------------------------------------------------------------------ #
    # 辅助工具
    # ------------------------------------------------------------------ #

    @staticmethod
    def _next_trade_date(trade_date: Optional[str]) -> Optional[str]:
        if not trade_date:
            return None
        try:
            dt = datetime.strptime(trade_date, "%Y%m%d") + timedelta(days=1)
            return dt.strftime("%Y%m%d")
        except ValueError:
            return None

    @staticmethod
    def _next_intraday_timestamp(trade_time: Optional[str]) -> Optional[str]:
        if not trade_time:
            return None
        fmt_candidates = ["%Y%m%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"]
        for fmt in fmt_candidates:
            try:
                dt = datetime.strptime(trade_time, fmt) + timedelta(minutes=1)
                return dt.strftime("%Y%m%d %H:%M:%S")
            except ValueError:
                continue
        return None

    @staticmethod
    def _intraday_metadata_key(ts_code: str, freq: str) -> str:
        return f"{ts_code}:{freq}"

    def _call_with_retry(
        self,
        func,
        *args,
        rate_limiter: Optional["RateLimiter"] = None,
        **kwargs,
    ):
        attempts = self.settings.retry_count
        last_error: Optional[Exception] = None

        for attempt in range(1, attempts + 1):
            if rate_limiter is not None:
                rate_limiter.wait()
            try:
                return func(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                self.logger.warning(
                    "调用 TuShare 接口失败（第 %s/%s 次）：%s", attempt, attempts, exc
                )
                if attempt < attempts:
                    time.sleep(self.settings.retry_pause)

        raise RuntimeError(f"TuShare 接口调用失败：{last_error}") from last_error


def run_daily_update(
    ts_codes: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> None:
    """
    命令行入口示例：更新全量日线数据。
    """
    manager = TushareDataManager()
    manager.update_daily_bars(ts_codes=ts_codes, start_date=start_date, end_date=end_date)


def run_intraday_update(
    ts_codes: Optional[List[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    freq: str = "1min",
) -> None:
    """
    命令行入口示例：更新分钟数据。
    """
    manager = TushareDataManager()
    manager.update_intraday_bars(ts_codes=ts_codes, start=start, end=end, freq=freq)


if __name__ == "__main__":
    run_daily_update()
