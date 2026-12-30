#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
股票策略信号扫描：以自选股组为核心，优先使用 WorkBuddy MCP 获取实时行情与 K 线。

数据源：
1. WorkBuddy MCP / westock-mcp（实时行情 + K线 + 分钟行情）
2. akshare 作为在线行情补充
3. 本地缓存重用，避免重复下载
4. 交易仪表盘/dashboard_data.csv 作为自选股列表与成本价格

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/pipeline/scan_stock_signals.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cockpit_core.utils.paths import STOCK_CACHE_DIR, SIGNALS_DIR, MONITOR_DIR
from cockpit_core.utils.io import write_parquet, write_json
from cockpit_core.strategies.builtin_stock_strategies import apply_all_stock_strategies


def ensure_module(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


def _kline_to_dataframe(kline_result: dict) -> Optional[pd.DataFrame]:
    """将 westock-mcp_data_kline 返回结果转换为 DataFrame"""
    if not kline_result.get("ok"):
        return None
    text = kline_result["data"].get("content", [{}])[0].get("text", "")
    try:
        inner = json.loads(text)
    except Exception:
        return None
    if not inner.get("ok"):
        return None
    nodes = inner.get("data", {}).get("nodes", [])
    if not nodes:
        return None
    df = pd.DataFrame(nodes)
    df = df.rename(columns={"last": "close"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    # 类型转换
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _quote_to_dict(quote_result: dict) -> Optional[dict]:
    """解析 westock-mcp_data_quote 返回的实时行情"""
    if not quote_result.get("ok"):
        return None
    text = quote_result["data"].get("content", [{}])[0].get("text", "")
    try:
        inner = json.loads(text)
    except Exception:
        return None
    if not inner.get("ok"):
        return None
    data = inner.get("data", {})
    if not data:
        return None
    return list(data.values())[0]


def download_stock_daily(
    code: str,
    start_date: str | None = None,
    end_date: str | None = None,
    max_age_days: int = 1,
) -> Optional[pd.DataFrame]:
    """
    获取单只股票日 K 数据，优先 WorkBuddy MCP -> 本地缓存 -> akshare。
    """
    cache_file = STOCK_CACHE_DIR / f"{code}_daily.parquet"

    # 缓存有效性检查
    if cache_file.exists():
        mtime = datetime.fromtimestamp(cache_file.stat().st_mtime)
        if (datetime.now() - mtime).days < max_age_days:
            try:
                df = pd.read_parquet(cache_file)
                if not df.empty and "date" in df.columns:
                    return df
            except Exception:
                pass

    # 1. WorkBuddy MCP
    try:
        from cockpit_core.pipeline.workbuddy_mcp_client import WorkBuddyMCPClient
        client = WorkBuddyMCPClient()
        limit = 120 if start_date is None else 500
        result = client.get_kline([code], period="day", limit=limit, start=start_date, end=end_date)
        df = _kline_to_dataframe(result)
        if df is not None and not df.empty:
            if start_date:
                df = df[df["date"] >= pd.to_datetime(start_date)]
            STOCK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            write_parquet(df, cache_file)
            return df
    except Exception as e:
        print(f"[warn] WorkBuddy MCP 获取 {code} K线失败: {e}")

    # 2. akshare 回退
    if not ensure_module("akshare"):
        print(f"[warn] akshare 未安装，无法在线获取 {code}")
        return None

    import akshare as ak

    try:
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")
        if start_date is None:
            start_date = "20240101"
        else:
            start_date = pd.to_datetime(start_date).strftime("%Y%m%d")

        df = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="qfq")
        if df is None or df.empty:
            return None

        df = df.rename(columns={
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "换手率": "turnover",
            "涨跌幅": "pct_change",
        })
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        df["code"] = code
        if "pct_change" not in df.columns or df["pct_change"].isna().all():
            df["pct_change"] = df["close"].pct_change() * 100

        STOCK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        write_parquet(df, cache_file)
        return df
    except Exception as e:
        print(f"[warn] akshare 下载 {code} 日 K 失败: {e}")
        return None


def load_watchlist(csv_path: Path = None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = Path("~/Desktop/TradeSystem_macOS20260119/交易仪表盘/dashboard_data.csv").expanduser()
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    return df


def scan_stock_signals(
    watchlist: Optional[pd.DataFrame] = None,
    start_date: str | None = None,
    max_age_days: int = 1,
) -> pd.DataFrame:
    if watchlist is None:
        watchlist = load_watchlist()

    if watchlist.empty or "股票代码" not in watchlist.columns:
        print("[warn] 自选股清单为空或缺少股票代码列")
        return pd.DataFrame()

    results = []
    quotes = []

    for _, row in watchlist.iterrows():
        code = str(row["股票代码"]).zfill(6)
        name = row.get("股票名称", "")
        current_price = row.get("当前价", np.nan)
        cost_price = row.get("成本价", np.nan)
        position = row.get("现有仓位", np.nan)

        df = download_stock_daily(code, start_date=start_date, max_age_days=max_age_days)

        # 实时行情
        try:
            from cockpit_core.pipeline.workbuddy_mcp_client import WorkBuddyMCPClient
            client = WorkBuddyMCPClient()
            quote_res = client.get_quote([code])
            quote = _quote_to_dict(quote_res)
            if quote:
                quotes.append({
                    "code": code,
                    "name": quote.get("name", name),
                    "price": quote.get("price"),
                    "change_percent": quote.get("change_percent"),
                    "volume": quote.get("volume"),
                    "amount": quote.get("amount"),
                    "turnover_rate": quote.get("turnover_rate"),
                    "pe_ratio": quote.get("pe_ratio"),
                    "pb_ratio": quote.get("pb_ratio"),
                    "total_market_cap": quote.get("total_market_cap"),
                    "time": quote.get("time"),
                })
                # 如果有实时价格，更新当前价
                if "price" in quote and quote["price"] is not None:
                    current_price = quote["price"]
        except Exception as e:
            print(f"[warn] WorkBuddy 实时行情 {code} 失败: {e}")

        if df is None or df.empty:
            # 没有历史 K 线，尝试从本地缓存读取昨收计算涨跌幅
            pct_change = np.nan
            try:
                cache_file = STOCK_CACHE_DIR / f"{code}_daily.parquet"
                if cache_file.exists():
                    cached = pd.read_parquet(cache_file)
                    cached = cached.sort_values("date")
                    if len(cached) >= 2:
                        prev_close = cached.iloc[-2]["close"]
                        if pd.notna(current_price) and current_price > 0 and pd.notna(prev_close) and prev_close > 0:
                            pct_change = (current_price - prev_close) / prev_close * 100
            except Exception:
                pass

            if pd.notna(current_price) and current_price > 0:
                results.append({
                    "date": pd.Timestamp.now().normalize(),
                    "code": code,
                    "name": name,
                    "close": current_price,
                    "current_price": current_price,
                    "cost_price": cost_price,
                    "position": position,
                    "pct_change": pct_change,
                    "volume": np.nan,
                    "turnover": np.nan,
                    "signals": "",
                    "signal_count": 0,
                    "details": {"data_source": "dashboard_current_price"},
                    "data_source": "dashboard",
                })
            continue

        latest = df.iloc[-1]
        signals, details = apply_all_stock_strategies(df, cost=cost_price)

        result = {
            "date": latest["date"],
            "code": code,
            "name": name,
            "close": latest["close"],
            "current_price": current_price if pd.notna(current_price) else latest["close"],
            "cost_price": cost_price,
            "position": position,
            "pct_change": latest.get("pct_change", np.nan),
            "volume": latest.get("volume", np.nan),
            "turnover": latest.get("turnover", np.nan),
            "signals": ",".join(signals),
            "signal_count": len(signals),
            "details": details,
            "data_source": "workbuddy" if ensure_module("requests") else "akshare",
        }
        results.append(result)

    # 导出实时行情监控
    if quotes:
        quotes_df = pd.DataFrame(quotes)
        write_parquet(quotes_df, MONITOR_DIR / "stock_realtime_quotes.parquet")
        write_json(quotes_df.to_dict("records"), MONITOR_DIR / "stock_realtime_quotes.json")
        print(f"[ok] 实时行情: {len(quotes_df)} 只 -> {MONITOR_DIR / 'stock_realtime_quotes.parquet'}")

    if not results:
        return pd.DataFrame()

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="signal_count", ascending=False).reset_index(drop=True)
    return results_df


def main():
    df = scan_stock_signals()
    if not df.empty:
        output_path = SIGNALS_DIR / "latest_stock_signals.parquet"
        write_parquet(df, output_path)
        print(f"[ok] 股票策略信号: {len(df)} 只 -> {output_path}")

        summary = {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "stock_count": len(df),
            "with_signals": int((df["signal_count"] > 0).sum()),
        }
        write_json(summary, SIGNALS_DIR / "latest_stock_signals_summary.json")
        print(f"[ok] 汇总: {SIGNALS_DIR / 'latest_stock_signals_summary.json'}")
    else:
        print("[warn] 没有生成股票信号")


if __name__ == "__main__":
    main()
