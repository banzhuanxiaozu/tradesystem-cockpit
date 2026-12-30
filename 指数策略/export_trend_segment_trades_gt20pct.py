#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量导出「趋势段策略」中最大收益率 > 阈值 的交易记录（低内存）。

默认策略规则（对应 multi_index_backtest_ui.py 的“趋势段策略”）：
- 买入：BASICTREND_SHORT == 1 且 ADX > 20
- 卖出：BASICTREND_SHORT != 1 或 ADX <= 20

输出字段：指数代码/名称、买入/卖出日期、买入/卖出价、收益率、最大收益率。
"""

from __future__ import annotations

import argparse
import gc
import os
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from index_path_utils import find_codebook_file, resolve_data_dir


def _build_processed_file_map(processed_dir: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not os.path.isdir(processed_dir):
        return mapping

    for filename in os.listdir(processed_dir):
        if not filename.endswith("_indicators.csv"):
            continue
        if "-" not in filename:
            continue
        index_code = filename.split("-", 1)[0]
        mapping[index_code] = os.path.join(processed_dir, filename)
    return mapping


def _load_indices_from_codebook(codebook_path: str) -> List[Tuple[str, str]]:
    df = pd.read_excel(codebook_path)
    if df.empty:
        return []

    code_col = "指数代码" if "指数代码" in df.columns else df.columns[0]
    name_col = None
    if "名称" in df.columns:
        name_col = "名称"
    elif len(df.columns) > 1:
        name_col = df.columns[1]

    indices: List[Tuple[str, str]] = []
    for _, row in df.iterrows():
        raw_code = row.get(code_col)
        if pd.isna(raw_code):
            continue
        code = str(raw_code).strip()
        if not code or code.lower() == "nan":
            continue

        name = code
        if name_col:
            raw_name = row.get(name_col)
            if raw_name is not None and not pd.isna(raw_name):
                name = str(raw_name).strip() or code

        indices.append((code, name))

    return indices


def _load_processed_data(
    file_path: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    require_open: bool,
) -> Optional[pd.DataFrame]:
    usecols = ["date", "close", "ADX", "BASICTREND_SHORT"]
    if require_open:
        usecols.insert(1, "open")

    try:
        df = pd.read_csv(file_path, encoding="utf-8-sig", usecols=usecols)
    except ValueError:
        # 兜底：少数文件列名可能不一致，退回全量读取再挑列
        df = pd.read_csv(file_path, encoding="utf-8-sig")
        missing = [c for c in usecols if c not in df.columns]
        if missing:
            return None
        df = df[usecols].copy()

    if "date" not in df.columns or "close" not in df.columns:
        return None

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].reset_index(drop=True)
    if df.empty:
        return None

    return df


def _get_execution_price(row: pd.Series, next_row: Optional[pd.Series], use_next_open: bool) -> float:
    close_price = float(row["close"])
    if use_next_open and next_row is not None and "open" in next_row:
        open_price = next_row.get("open")
        if open_price is not None and pd.notna(open_price) and float(open_price) > 0:
            return float(open_price)
    return close_price


def backtest_trend_segment_trades(
    df: pd.DataFrame,
    initial_capital: float,
    commission_rate: float,
    use_next_open: bool,
) -> List[dict]:
    cash = float(initial_capital)
    position = 0
    trades: List[dict] = []

    for i in range(len(df)):
        row = df.iloc[i]
        next_row = df.iloc[i + 1] if i + 1 < len(df) else None

        close_price = float(row["close"])

        # 更新当前持仓最大收益率（按收盘价盯市，包含潜在卖出手续费）
        if position > 0 and trades:
            current_value = position * close_price
            potential_commission = current_value * commission_rate
            current_cost = trades[-1].get("cost", 0.0) or 0.0
            if current_cost > 0:
                current_profit = current_value - potential_commission - current_cost
                current_return = current_profit / current_cost
                prev_max_return = trades[-1].get("max_return", 0.0) or 0.0
                if current_return > prev_max_return:
                    trades[-1]["max_return"] = current_return

        trend_short = row.get("BASICTREND_SHORT")
        adx = row.get("ADX")

        buy_signal = (trend_short == 1) and (adx > 20)
        sell_signal = (trend_short != 1) or (adx < 20) or (adx == 20)

        if position > 0 and bool(sell_signal):
            sell_price = _get_execution_price(row, next_row, use_next_open)
            sell_value = position * sell_price
            sell_commission = sell_value * commission_rate
            cash += sell_value - sell_commission

            trade_cost = trades[-1].get("cost", 0.0) or 0.0
            trade_profit = sell_value - sell_commission - trade_cost
            trade_return = (trade_profit / trade_cost) if trade_cost > 0 else 0.0

            prev_max_return = trades[-1].get("max_return", 0.0) or 0.0
            if trade_return > prev_max_return:
                trades[-1]["max_return"] = trade_return

            trades[-1].update(
                {
                    "sell_date": row["date"],
                    "sell_price": sell_price,
                    "sell_value": sell_value,
                    "sell_commission": sell_commission,
                    "profit": trade_profit,
                    "return": trade_return,
                }
            )
            position = 0

        elif position == 0 and bool(buy_signal):
            buy_price = _get_execution_price(row, next_row, use_next_open)
            if buy_price <= 0 or pd.isna(buy_price):
                continue

            available_cash = cash
            max_shares = int(available_cash * 0.99 / buy_price)
            if max_shares <= 0:
                continue

            position = max_shares
            buy_value = position * buy_price
            buy_commission = buy_value * commission_rate
            cash -= (buy_value + buy_commission)

            trades.append(
                {
                    "buy_date": row["date"],
                    "buy_price": buy_price,
                    "shares": position,
                    "cost": buy_value + buy_commission,
                    "buy_value": buy_value,
                    "buy_commission": buy_commission,
                    "max_return": 0.0,
                }
            )

    # 回测结束仍有持仓：按最后收盘价平仓
    if position > 0 and trades:
        last_row = df.iloc[-1]
        last_price = float(last_row["close"])
        sell_value = position * last_price
        sell_commission = sell_value * commission_rate
        cash += sell_value - sell_commission

        trade_cost = trades[-1].get("cost", 0.0) or 0.0
        trade_profit = sell_value - sell_commission - trade_cost
        trade_return = (trade_profit / trade_cost) if trade_cost > 0 else 0.0

        prev_max_return = trades[-1].get("max_return", 0.0) or 0.0
        if trade_return > prev_max_return:
            trades[-1]["max_return"] = trade_return

        trades[-1].update(
            {
                "sell_date": last_row["date"],
                "sell_price": last_price,
                "sell_value": sell_value,
                "sell_commission": sell_commission,
                "profit": trade_profit,
                "return": trade_return,
            }
        )
        position = 0

    return trades


def _fmt_date(value) -> str:
    if value is None:
        return ""
    try:
        return pd.to_datetime(value).strftime("%Y-%m-%d")
    except Exception:
        return str(value)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="csi_data", help="指数日线数据目录（默认：csi_data）")
    parser.add_argument("--start", default="2018-12-31", help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"), help="结束日期 YYYY-MM-DD")
    parser.add_argument("--threshold", type=float, default=0.20, help="最大收益率阈值（默认 0.20=20%）")
    parser.add_argument("--initial-capital", type=float, default=10_000_000, help="初始资金（默认 1000万）")
    parser.add_argument("--commission", type=float, default=0.0002, help="手续费率（默认 0.0002=0.02%）")
    parser.add_argument(
        "--use-next-open",
        action="store_true",
        help="信号次日开盘成交（默认按当日收盘价）",
    )
    parser.add_argument(
        "--output",
        default="",
        help="输出文件路径（.xlsx 或 .csv）。默认写入 results/ 下。",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    data_dir = resolve_data_dir(args.data_dir)
    processed_dir = os.path.join(os.path.dirname(data_dir), "processed_data")
    processed_map = _build_processed_file_map(processed_dir)

    codebook_path = find_codebook_file("ETF代码.xlsx", data_dir)
    if not codebook_path:
        raise SystemExit("未找到 ETF代码.xlsx（代码清单）。")

    indices = _load_indices_from_codebook(codebook_path)
    if not indices:
        raise SystemExit(f"ETF代码.xlsx 为空或解析失败: {codebook_path}")

    start_date = pd.to_datetime(args.start)
    end_date = pd.to_datetime(args.end)
    if start_date >= end_date:
        raise SystemExit("start 必须早于 end")

    threshold = float(args.threshold)
    require_open = bool(args.use_next_open)

    export_rows: List[dict] = []
    total = len(indices)

    for idx, (index_code, index_name) in enumerate(indices, start=1):
        file_path = processed_map.get(index_code)
        if not file_path or not os.path.exists(file_path):
            continue

        df = _load_processed_data(file_path, start_date, end_date, require_open=require_open)
        if df is None or df.empty:
            continue

        trades = backtest_trend_segment_trades(
            df,
            initial_capital=float(args.initial_capital),
            commission_rate=float(args.commission),
            use_next_open=bool(args.use_next_open),
        )

        for trade in trades:
            max_ret = trade.get("max_return")
            if max_ret is None:
                max_ret = trade.get("return", 0.0) or 0.0
            try:
                max_ret_f = float(max_ret)
            except Exception:
                continue
            if max_ret_f <= threshold:
                continue

            export_rows.append(
                {
                    "指数代码": index_code,
                    "指数名称": index_name,
                    "买入日期": _fmt_date(trade.get("buy_date")),
                    "卖出日期": _fmt_date(trade.get("sell_date")),
                    "买入价": trade.get("buy_price", ""),
                    "卖出价": trade.get("sell_price", ""),
                    "收益率(%)": float(trade.get("return", 0.0) or 0.0) * 100,
                    "最大收益率(%)": max_ret_f * 100,
                }
            )

        if idx % 10 == 0 or idx == total:
            print(f"[{idx}/{total}] {index_code} {index_name} -> 当前累计 {len(export_rows)} 笔>阈值交易")

        # 主动释放中间对象，减少峰值内存
        del df, trades
        if idx % 20 == 0:
            gc.collect()

    if not export_rows:
        print("没有找到满足条件的交易（最大收益率未超过阈值）")
        return 0

    out_path = args.output.strip()
    if not out_path:
        os.makedirs("results", exist_ok=True)
        out_path = os.path.join(
            "results",
            f"trend_segment_trades_gt{int(threshold * 100)}pct_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
        )

    df_out = pd.DataFrame(export_rows)
    if "最大收益率(%)" in df_out.columns:
        df_out = df_out.sort_values(by="最大收益率(%)", ascending=False)

    if out_path.lower().endswith(".csv"):
        df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
    else:
        if not out_path.lower().endswith(".xlsx"):
            out_path = f"{out_path}.xlsx"
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            df_out.to_excel(writer, sheet_name="trades_gt_threshold", index=False)

    print(f"导出完成：{out_path}（共 {len(df_out)} 笔交易）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

