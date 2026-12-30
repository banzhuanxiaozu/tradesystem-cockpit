"""
观察池 -> 交易池（周期选池）回测

你的设想：
- 总观察池：14个指数（已排除 399673 创业板50）
- 每个周期开始（季度/每月）选 4 个指数作为“交易标的”
- 周期内不换池，只等待这些指数触发原策略信号并执行

本脚本做的事情：
- 用你本地已有的“交易明细（按信号生成的交易）”作为信号与结果来源；
- 用 `指数策略/processed_data/*_indicators.csv` 的指标序列，在每个调仓日对指数打分并选Top4；
- 事件驱动组合模拟：收益在卖出日一次性结算（无逐日盯市），用于比较“选池”对 CAGR/回撤/交易次数的影响。

注意：
- 该口径与之前你做的“卖出日结算”一致，但回撤会偏乐观（不包含持仓期间的浮动回撤）。
"""

from __future__ import annotations

import argparse
import glob
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


UNIVERSE_14 = [
    "980017",
    "931494",
    "930986",
    "H30182",
    "930652",
    "930713",
    "931079",
    "930997",
    "000941",
    "930708",
    "930598",
    "930726",
    "H30270",
    "932000",
]


@dataclass(frozen=True)
class Trade:
    code: str
    buy: pd.Timestamp
    sell: pd.Timestamp
    factor: float


@dataclass
class Slot:
    code: Optional[str]
    value: float
    open_sell: Optional[pd.Timestamp] = None
    open_factor: Optional[float] = None

    @property
    def is_open(self) -> bool:
        return self.open_sell is not None


def fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def find_indicator_file(processed_dir: str, code: str) -> str:
    pattern = os.path.join(processed_dir, f"{code}-*_indicators.csv")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"找不到指数 {code} 的指标文件: {pattern}")
    return matches[0]


def load_indicators(processed_dir: str, codes: Iterable[str], cols: List[str]) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for code in codes:
        path = find_indicator_file(processed_dir, code)
        df = pd.read_csv(path, usecols=lambda c: c == "date" or c in cols, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
        out[code] = df
    return out


def load_trades(trades_xlsx: str, universe: List[str]) -> List[Trade]:
    usecols = [
        "指数代码",
        "买入日期",
        "卖出日期",
        "最终收益率(%)",
        "买入日_ADX",
        "买入日_high",
        "买入日_low",
    ]
    df = pd.read_excel(trades_xlsx, usecols=usecols)
    df = df.dropna(subset=["指数代码", "买入日期", "卖出日期", "最终收益率(%)", "买入日_ADX", "买入日_high", "买入日_low"])
    df["指数代码"] = df["指数代码"].astype(str)
    df = df[df["指数代码"].isin(set(universe))].copy()
    df["买入日期"] = pd.to_datetime(df["买入日期"])
    df["卖出日期"] = pd.to_datetime(df["卖出日期"])
    df["ret"] = pd.to_numeric(df["最终收益率(%)"], errors="coerce").astype(float) / 100.0
    df = df.dropna(subset=["ret"])

    trades: List[Trade] = []
    for _, row in df.iterrows():
        trades.append(
            Trade(
                code=str(row["指数代码"]),
                buy=pd.to_datetime(row["买入日期"]),
                sell=pd.to_datetime(row["卖出日期"]),
                factor=float(1.0 + row["ret"]),
            )
        )
    trades.sort(key=lambda t: (t.buy, t.sell, t.code))
    return trades


def build_trade_lookup(trades: List[Trade]) -> Dict[Tuple[str, pd.Timestamp], Trade]:
    lookup: Dict[Tuple[str, pd.Timestamp], Trade] = {}
    dup = 0
    for t in trades:
        key = (t.code, t.buy)
        if key in lookup:
            dup += 1
            continue
        lookup[key] = t
    if dup:
        print(f"[WARN] 发现重复买入日记录 {dup} 条，已忽略重复项。")
    return lookup


def get_rebalance_dates(trading_dates: List[pd.Timestamp], frequency: str) -> List[pd.Timestamp]:
    if not trading_dates:
        return []
    out: List[pd.Timestamp] = []
    last_key = None
    for d in trading_dates:
        if frequency == "monthly":
            key = (d.year, d.month)
        elif frequency == "quarterly":
            key = (d.year, (d.month - 1) // 3 + 1)
        else:
            raise ValueError("frequency must be monthly or quarterly")

        if key != last_key:
            out.append(d)
            last_key = key
    return out


def last_available(df: pd.DataFrame, asof: pd.Timestamp) -> Optional[pd.Timestamp]:
    if asof in df.index:
        return asof
    loc = df.index.searchsorted(asof, side="right") - 1
    if loc < 0:
        return None
    return df.index[int(loc)]


def compute_scores(
    indicators: Dict[str, pd.DataFrame],
    asof: pd.Timestamp,
    score_col: str,
    score_window: int,
    eligible_codes: Iterable[str],
) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for code in eligible_codes:
        df = indicators[code]
        d = last_available(df, asof)
        if d is None or score_col not in df.columns:
            continue
        series = pd.to_numeric(df.loc[:d, score_col], errors="coerce").dropna()
        if series.empty:
            continue
        tail = series.tail(score_window) if score_window > 1 else series.tail(1)
        scores[code] = float(tail.mean())
    return scores


def compute_corr_matrix(
    indicators: Dict[str, pd.DataFrame],
    asof: pd.Timestamp,
    lookback: int,
    codes: List[str],
) -> Optional[pd.DataFrame]:
    if lookback <= 0:
        return None

    rets = []
    for code in codes:
        df = indicators[code]
        d = last_available(df, asof)
        if d is None or "close" not in df.columns:
            continue
        close = pd.to_numeric(df.loc[:d, "close"], errors="coerce").dropna().tail(lookback + 1)
        if len(close) < 30:
            continue
        r = close.pct_change().dropna().rename(code)
        rets.append(r)

    if len(rets) < 2:
        return None

    aligned = pd.concat(rets, axis=1, join="inner").dropna()
    if len(aligned) < 30:
        return None
    return aligned.corr()


def select_top_k(
    scores: Dict[str, float],
    k: int,
    locked: List[str],
    corr: Optional[pd.DataFrame],
    corr_threshold: float,
) -> List[str]:
    chosen: List[str] = list(locked)
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    for code, _ in ordered:
        if code in chosen:
            continue
        if len(chosen) >= k:
            break

        if corr is not None and chosen and code in corr.columns:
            ok = True
            for c in chosen:
                if c in corr.columns:
                    v = float(corr.loc[code, c])
                    if np.isfinite(v) and v > corr_threshold:
                        ok = False
                        break
            if not ok:
                continue

        chosen.append(code)

    # 若相关性约束导致不足k，放宽补齐
    if len(chosen) < k:
        for code, _ in ordered:
            if code in chosen:
                continue
            chosen.append(code)
            if len(chosen) >= k:
                break

    return chosen[:k]


def simulate_baseline_all(
    trades: List[Trade],
    trading_dates: List[pd.Timestamp],
    universe: List[str],
) -> Tuple[pd.DataFrame, float, float, float, int]:
    trade_lookup = build_trade_lookup(trades)
    n = len(universe)
    slots = [Slot(code=code, value=1.0 / n) for code in universe]

    equity_points = []
    executed = 0

    for d in trading_dates:
        for slot in slots:
            if slot.is_open and slot.open_sell == d:
                slot.value *= float(slot.open_factor)
                slot.open_sell = None
                slot.open_factor = None

        for slot in slots:
            if slot.is_open:
                continue
            t = trade_lookup.get((str(slot.code), d))
            if t is None:
                continue
            slot.open_sell = t.sell
            slot.open_factor = t.factor
            executed += 1

        equity_points.append((d, float(sum(s.value for s in slots))))

    equity = pd.Series([v for _, v in equity_points], index=pd.to_datetime([d for d, _ in equity_points]), name="equity")
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    days = (equity.index[-1] - equity.index[0]).days
    cagr = float((1.0 + total_return) ** (365.25 / days) - 1.0) if days > 0 else np.nan
    max_dd = float((equity / equity.cummax() - 1.0).min())

    equity_curve = equity.reset_index().rename(columns={"index": "date"})
    return equity_curve, total_return, cagr, max_dd, executed


def simulate_periodic_pool(
    trades: List[Trade],
    indicators: Dict[str, pd.DataFrame],
    trading_dates: List[pd.Timestamp],
    rebalance_dates: List[pd.Timestamp],
    universe: List[str],
    pool_size: int,
    score_col: str,
    score_window: int,
    corr_lookback: int,
    corr_threshold: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, float, float, float, int, float]:
    trade_lookup = build_trade_lookup(trades)
    slots = [Slot(code=None, value=1.0 / pool_size) for _ in range(pool_size)]

    selection_rows = []
    equity_points = []
    turnover_list: List[float] = []
    last_selected: List[str] = []
    executed = 0

    rebalance_set = set(rebalance_dates)

    for d in trading_dates:
        # close
        for slot in slots:
            if slot.is_open and slot.open_sell == d:
                slot.value *= float(slot.open_factor)
                slot.open_sell = None
                slot.open_factor = None

        # rebalance: 只替换空闲槽位（有持仓的锁定）
        if d in rebalance_set:
            locked_codes = [str(s.code) for s in slots if s.code is not None and s.is_open]
            free_slots = [s for s in slots if not s.is_open]

            eligible_codes = [c for c in universe if c not in locked_codes]
            scores = compute_scores(indicators, d, score_col=score_col, score_window=score_window, eligible_codes=eligible_codes)
            corr = compute_corr_matrix(indicators, d, lookback=corr_lookback, codes=eligible_codes)
            selection = select_top_k(scores, k=pool_size, locked=locked_codes, corr=corr, corr_threshold=corr_threshold)

            # 降低无意义换手：空闲槽位中仍在selection的优先保留
            current_free_codes = [str(s.code) for s in free_slots if s.code is not None]
            keep_free = [c for c in current_free_codes if c in selection and c not in locked_codes]
            need = [c for c in selection if c not in locked_codes and c not in keep_free]

            for s in free_slots:
                if s.code is None:
                    continue
                if str(s.code) not in keep_free:
                    s.code = None

            for code in need:
                for s in free_slots:
                    if s.code is None:
                        s.code = code
                        break

            # 若仍有空槽位，用剩余指数补齐（避免早期数据不足导致空）
            remaining = [c for c in universe if c not in locked_codes and c not in [str(s.code) for s in slots if s.code is not None]]
            for s in slots:
                if s.code is None and remaining:
                    s.code = remaining.pop(0)

            selected_codes = [str(s.code) for s in slots if s.code is not None]
            selected_codes = list(dict.fromkeys(selected_codes))

            if last_selected:
                turnover = len(set(last_selected).symmetric_difference(set(selected_codes))) / 2.0
                turnover_list.append(turnover)
            last_selected = selected_codes

            selection_rows.append({"date": d, "selected": ",".join(selected_codes)})

        # open (only if slot assigned + flat)
        for slot in slots:
            if slot.code is None or slot.is_open:
                continue
            t = trade_lookup.get((str(slot.code), d))
            if t is None:
                continue
            slot.open_sell = t.sell
            slot.open_factor = t.factor
            executed += 1

        equity_points.append((d, float(sum(s.value for s in slots))))

    equity = pd.Series([v for _, v in equity_points], index=pd.to_datetime([d for d, _ in equity_points]), name="equity")
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    days = (equity.index[-1] - equity.index[0]).days
    cagr = float((1.0 + total_return) ** (365.25 / days) - 1.0) if days > 0 else np.nan
    max_dd = float((equity / equity.cummax() - 1.0).min())
    turnover_avg = float(np.mean(turnover_list)) if turnover_list else 0.0

    equity_curve = equity.reset_index().rename(columns={"index": "date"})
    selection_history = pd.DataFrame(selection_rows)
    return equity_curve, selection_history, total_return, cagr, max_dd, executed, turnover_avg


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", default="交易明细_20260103_211114.xlsx", help="交易明细Excel（策略信号/结果）")
    parser.add_argument("--processed-dir", default="指数策略/processed_data", help="指标CSV目录")
    parser.add_argument("--exclude", default="", help="从池子排除的指数代码（逗号分隔）")
    parser.add_argument("--pool-size", type=int, default=4, help="每周期交易池大小")
    parser.add_argument("--score-col", default="POSITION_OPT", help="选池排序列（来自*_indicators.csv）")
    parser.add_argument("--score-window", type=int, default=5, help="评分平滑窗口（近N日均值）")
    parser.add_argument("--corr-lookback", type=int, default=250, help="相关性回看天数（0=不做相关约束）")
    parser.add_argument("--corr-threshold", type=float, default=0.90, help="相关性上限（>则视为同质，跳过）")
    parser.add_argument("--frequencies", default="quarterly,monthly", help="调仓频率: quarterly,monthly（逗号分隔）")
    parser.add_argument("--output", default="", help="输出Excel（可选）")
    args = parser.parse_args()

    exclude = [c.strip() for c in str(args.exclude).split(",") if c.strip()]
    universe = [c for c in UNIVERSE_14 if c not in set(exclude)]
    if len(universe) < args.pool_size:
        raise ValueError(f"universe({len(universe)}) < pool-size({args.pool_size})，请调整。")

    trades = load_trades(args.trades, universe=universe)
    if not trades:
        raise RuntimeError("未加载到任何交易记录（请检查交易明细与指数代码）")

    indicators = load_indicators(args.processed_dir, universe, cols=["close", args.score_col])

    start = min(t.buy for t in trades)
    end = max(t.sell for t in trades)

    # trading calendar：取“并集”，避免部分指数起始年份不同导致交易日历截断
    all_dates = set()
    for code in universe:
        all_dates.update([d for d in indicators[code].index if start <= d <= end])
    calendar = sorted(pd.to_datetime(list(all_dates)).unique().tolist())
    if not calendar:
        raise RuntimeError("交易日历为空（请检查processed_data是否覆盖交易区间）")

    base_equity, base_total, base_cagr, base_dd, base_trades = simulate_baseline_all(trades, calendar, universe=universe)

    print("=== 基准（全池） ===")
    print(f"Universe={len(universe)} trades={base_trades} CAGR={fmt_pct(base_cagr)} total={fmt_pct(base_total)} maxDD={fmt_pct(base_dd)}")

    freqs = [f.strip() for f in str(args.frequencies).split(",") if f.strip()]
    summary_rows = []
    outputs: Dict[str, Dict[str, pd.DataFrame]] = {}

    for freq in freqs:
        rebalance_dates = get_rebalance_dates(calendar, frequency=freq)
        if not rebalance_dates:
            print(f"[WARN] {freq}: 无调仓日")
            continue

        equity, selection, total_return, cagr, max_dd, executed, turnover_avg = simulate_periodic_pool(
            trades=trades,
            indicators=indicators,
            trading_dates=calendar,
            rebalance_dates=rebalance_dates,
            universe=universe,
            pool_size=args.pool_size,
            score_col=args.score_col,
            score_window=args.score_window,
            corr_lookback=args.corr_lookback,
            corr_threshold=float(args.corr_threshold),
        )

        print(f"\n=== 选池：{freq} 选{args.pool_size}（score={args.score_col}, win={args.score_window}） ===")
        print(
            f"trades={executed} keep={executed/base_trades*100:.1f}% "
            f"CAGR={fmt_pct(cagr)} diff={fmt_pct(cagr-base_cagr)} maxDD={fmt_pct(max_dd)} "
            f"avg_turnover_per_rebalance={turnover_avg:.2f}"
        )

        summary_rows.append(
            {
                "frequency": freq,
                "pool_size": args.pool_size,
                "score_col": args.score_col,
                "score_window": args.score_window,
                "corr_lookback": args.corr_lookback,
                "corr_threshold": args.corr_threshold,
                "trades": executed,
                "keep_ratio": executed / base_trades if base_trades else np.nan,
                "total_return": total_return,
                "cagr": cagr,
                "cagr_diff": cagr - base_cagr,
                "max_drawdown": max_dd,
                "turnover_per_rebalance": turnover_avg,
            }
        )

        outputs[freq] = {"equity": equity, "selection": selection}

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values(["cagr", "trades"], ascending=[False, True])

    output_path = args.output
    if not output_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"观察池到交易池回测_{ts}.xlsx"

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        pd.DataFrame(
            [
                {
                    "baseline_universe": len(universe),
                    "baseline_trades": base_trades,
                    "baseline_total_return": base_total,
                    "baseline_cagr": base_cagr,
                    "baseline_max_drawdown": base_dd,
                }
            ]
        ).to_excel(writer, sheet_name="baseline", index=False)

        base_equity.to_excel(writer, sheet_name="baseline_equity", index=False)

        if not summary.empty:
            summary.to_excel(writer, sheet_name="summary", index=False)

        for freq, data in outputs.items():
            data["equity"].to_excel(writer, sheet_name=f"{freq}_equity", index=False)
            data["selection"].to_excel(writer, sheet_name=f"{freq}_selection", index=False)

    print(f"\n已保存: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
