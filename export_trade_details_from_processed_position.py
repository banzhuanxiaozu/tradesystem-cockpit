"""
从 processed_data 的指标CSV（含 POSITION）生成“交易明细”Excel（buy/sell 事件）。

用途
- 当 processed_data 已更新到最新交易日，但 UI 导出的 交易明细_*.xlsx 仍停留在旧日期时，
  用该脚本在不启动 UI 的情况下，重建交易明细并延长到指定 end 日期。

信号规则（与 UI 默认一致，见 export_u37_trades_position_rules.py 文档段）
- 买入：POSITION > 20 且当前未持仓
- 卖出：POSITION < 50 且当前持仓中
- 若到 end 仍持仓：强制以 end（该指数最后一个可用交易日）收盘价平仓

收益口径（与交易明细一致）
- 以收盘价 close 计算 gross = sell_close / buy_close
- 交易费率 fee（默认 1bp 单边）：factor = gross * (1-fee)^2
- 最终收益率(%) = (factor - 1) * 100

数据清洗（与 load_trades(require_buyday_ohlc=True) 口径一致）
- 仅“记录”买入日 OHLC 完整的交易；若买入日 OHLC 缺失则该交易写入 removed（但仍保持持仓状态推进，
  以保证后续交易时序与 UI 原始交易明细一致）。

输出
- trades：可直接用于 optimize_rotation_score.load_trades 的交易明细
- removed：因买入日 OHLC 缺失而未记录的交易（便于审计）
- summary：汇总统计
"""

from __future__ import annotations

import argparse
import glob
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import optimize_rotation_score as ors


def _find_indicator_file(processed_dir: str, code: str) -> Optional[str]:
    code = str(code).strip()
    if not code:
        return None
    pat = str(Path(processed_dir) / f"{code}-*_indicators.csv")
    m = glob.glob(pat)
    if m:
        return m[0]
    pat = str(Path(processed_dir) / f"{code}*_indicators.csv")
    m = glob.glob(pat)
    return m[0] if m else None


def _pick_end_date(processed_dir: str, end: str) -> pd.Timestamp:
    if str(end).strip():
        return pd.to_datetime(end)
    # 默认用沪深300的最新日期作为“今天”
    f = _find_indicator_file(processed_dir, "000300")
    if not f:
        raise RuntimeError("未提供 --end 且找不到 000300 指标文件，无法自动确定 end 日期")
    df = pd.read_csv(f, usecols=["date"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    dmax = df["date"].max()
    if pd.isna(dmax):
        raise RuntimeError("000300 指标文件 date 列为空，无法自动确定 end 日期")
    return pd.to_datetime(dmax)


def _load_universe_codes_and_names(trades_xlsx: str, sheet: str) -> Tuple[List[str], Dict[str, str]]:
    df = pd.read_excel(trades_xlsx, sheet_name=sheet, usecols=["指数代码", "指数名称"])
    df = df.dropna(subset=["指数代码"]).copy()
    df["code"] = df["指数代码"].map(ors.normalize_index_code)
    df["name"] = df["指数名称"].astype(str)
    df = df[df["code"].astype(str).str.strip().astype(bool)]

    codes = sorted(dict.fromkeys(df["code"].astype(str).tolist()))
    name_map: Dict[str, str] = {}
    for c, g in df.groupby("code"):
        vc = g["name"].value_counts()
        if not vc.empty:
            name_map[str(c)] = str(vc.index[0])
    return codes, name_map


def _is_finite_ohlc(o: float, h: float, l: float, c: float) -> bool:
    return bool(np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c))


def generate_trades_for_code(
    *,
    code: str,
    name: str,
    indicator_path: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    buy_th: float,
    sell_th: float,
    fee: float,
    require_buyday_ohlc: bool,
) -> Tuple[List[dict], List[dict]]:
    usecols = ["date", "open", "high", "low", "close", "POSITION"]
    df = pd.read_csv(indicator_path, usecols=[c for c in usecols])
    if df.empty:
        return [], []

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    df = df[(df["date"] >= pd.to_datetime(start)) & (df["date"] <= pd.to_datetime(end))].copy()
    df = df.sort_values("date").reset_index(drop=True)
    if df.empty:
        return [], []

    dates = pd.to_datetime(df["date"]).to_numpy(dtype="datetime64[ns]")
    open_ = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=float)
    high = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    pos = pd.to_numeric(df["POSITION"], errors="coerce").to_numpy(dtype=float)

    kept: List[dict] = []
    removed: List[dict] = []

    in_pos = False
    buy_i: Optional[int] = None
    buy_close: Optional[float] = None
    buy_ohlc: Optional[Tuple[float, float, float, float]] = None

    trade_seq = 0
    fee_factor = float((1.0 - float(fee)) ** 2)

    def _record(
        *,
        buy_idx: int,
        sell_idx: int,
        buy_price: float,
        sell_price: float,
        ok_ohlc: bool,
    ) -> None:
        nonlocal trade_seq
        trade_seq += 1
        buy_date = pd.to_datetime(dates[buy_idx])
        sell_date = pd.to_datetime(dates[sell_idx])
        factor = float(sell_price / buy_price) * fee_factor
        ret_pct = (factor - 1.0) * 100.0
        row = {
            "指数代码": str(code),
            "指数名称": str(name),
            "交易序号": int(trade_seq),
            "买入日期": buy_date,
            "卖出日期": sell_date,
            "最终收益率(%)": float(ret_pct),
            "买入价": float(buy_price),
            "卖出价": float(sell_price),
            "买入日数据日期": buy_date,
            "买入日_open": float(open_[buy_idx]) if np.isfinite(open_[buy_idx]) else np.nan,
            "买入日_high": float(high[buy_idx]) if np.isfinite(high[buy_idx]) else np.nan,
            "买入日_low": float(low[buy_idx]) if np.isfinite(low[buy_idx]) else np.nan,
            "买入日_close": float(close[buy_idx]) if np.isfinite(close[buy_idx]) else np.nan,
        }
        if bool(require_buyday_ohlc) and (not ok_ohlc):
            row["reason"] = "buyday_ohlc_missing"
            removed.append(row)
        else:
            kept.append(row)

    n = len(dates)
    for i in range(n):
        p = float(pos[i]) if np.isfinite(pos[i]) else np.nan
        c = float(close[i]) if np.isfinite(close[i]) else np.nan
        if not np.isfinite(p) or not np.isfinite(c):
            continue

        if not in_pos:
            if p > float(buy_th):
                in_pos = True
                buy_i = int(i)
                buy_close = float(c)
                buy_ohlc = (float(open_[i]), float(high[i]), float(low[i]), float(close[i]))
        else:
            if p < float(sell_th):
                if buy_i is not None and buy_close is not None:
                    o, h, l, bc = buy_ohlc if buy_ohlc is not None else (np.nan, np.nan, np.nan, np.nan)
                    ok_ohlc = _is_finite_ohlc(o, h, l, bc)
                    _record(buy_idx=int(buy_i), sell_idx=int(i), buy_price=float(buy_close), sell_price=float(c), ok_ohlc=ok_ohlc)
                in_pos = False
                buy_i = None
                buy_close = None
                buy_ohlc = None

    # force close at last available date within [start,end]
    if in_pos and buy_i is not None and buy_close is not None:
        last_i = int(n - 1)
        # 若最后一日 close 非法，则向前找最后一个有效 close
        j = last_i
        while j >= 0 and (not np.isfinite(close[j]) or close[j] <= 0):
            j -= 1
        if j >= 0:
            o, h, l, bc = buy_ohlc if buy_ohlc is not None else (np.nan, np.nan, np.nan, np.nan)
            ok_ohlc = _is_finite_ohlc(o, h, l, bc)
            _record(buy_idx=int(buy_i), sell_idx=int(j), buy_price=float(buy_close), sell_price=float(close[j]), ok_ohlc=ok_ohlc)

    return kept, removed


def main() -> int:
    p = argparse.ArgumentParser(description="从 processed_data 生成交易明细（POSITION>20 买入 / POSITION<50 卖出）")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--universe-from", default="交易明细_20260103_211114_clean_ohlc.xlsx", help="用于取 universe 代码与名称映射的交易明细")
    p.add_argument("--sheet", default="trades")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default="", help="默认自动取 000300 的最新 date")
    p.add_argument("--buy-th", type=float, default=20.0)
    p.add_argument("--sell-th", type=float, default=50.0)
    p.add_argument("--fee", type=float, default=0.0001, help="单边费率（默认 1bp）")
    p.add_argument("--no-require-buyday-ohlc", action="store_true", help="不强制买入日OHLC完整（不建议）")
    p.add_argument("--out", default="", help="输出xlsx（默认带时间戳）")
    args = p.parse_args()

    start = pd.to_datetime(str(args.start))
    end = _pick_end_date(str(args.processed_dir), str(args.end))
    require_buyday_ohlc = not bool(args.no_require_buyday_ohlc)

    universe, name_map = _load_universe_codes_and_names(str(args.universe_from), str(args.sheet))
    if not universe:
        raise RuntimeError("universe 为空：请检查 --universe-from / --sheet")

    kept_all: List[dict] = []
    removed_all: List[dict] = []
    missing_codes: List[str] = []

    for code in universe:
        ind_path = _find_indicator_file(str(args.processed_dir), str(code))
        if not ind_path:
            missing_codes.append(str(code))
            continue
        name = name_map.get(str(code), "")
        kept, removed = generate_trades_for_code(
            code=str(code),
            name=str(name),
            indicator_path=str(ind_path),
            start=start,
            end=end,
            buy_th=float(args.buy_th),
            sell_th=float(args.sell_th),
            fee=float(args.fee),
            require_buyday_ohlc=require_buyday_ohlc,
        )
        kept_all.extend(kept)
        removed_all.extend(removed)

    trades_df = pd.DataFrame(kept_all).sort_values(["买入日期", "卖出日期", "指数代码"]).reset_index(drop=True)
    removed_df = pd.DataFrame(removed_all).sort_values(["买入日期", "卖出日期", "指数代码"]).reset_index(drop=True)

    # summary
    summary_rows = [
        {"metric": "processed_dir", "value": str(args.processed_dir)},
        {"metric": "universe_from", "value": str(args.universe_from)},
        {"metric": "universe_codes", "value": int(len(universe))},
        {"metric": "missing_indicator_codes", "value": int(len(missing_codes))},
        {"metric": "start", "value": start.date().isoformat()},
        {"metric": "end", "value": end.date().isoformat()},
        {"metric": "buy_th", "value": float(args.buy_th)},
        {"metric": "sell_th", "value": float(args.sell_th)},
        {"metric": "fee", "value": float(args.fee)},
        {"metric": "require_buyday_ohlc", "value": bool(require_buyday_ohlc)},
        {"metric": "trades_kept", "value": int(len(trades_df))},
        {"metric": "trades_removed", "value": int(len(removed_df))},
        {"metric": "kept_ratio", "value": float(len(trades_df) / max(1, (len(trades_df) + len(removed_df))))},
    ]
    summary = pd.DataFrame(summary_rows)
    missing_df = pd.DataFrame({"code": missing_codes})

    out_path = str(args.out).strip()
    if not out_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"交易明细_generated_position_{end.strftime('%Y%m%d')}_{ts}.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        trades_df.to_excel(writer, sheet_name="trades", index=False)
        removed_df.to_excel(writer, sheet_name="removed", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        if not missing_df.empty:
            missing_df.to_excel(writer, sheet_name="missing_indicator_codes", index=False)

    print(f"OK -> {out_path}")
    print(summary.to_string(index=False))
    if missing_codes:
        print(f"\n[WARN] missing indicator files: {len(missing_codes)} codes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
