"""
行业轮动：观察池 -> 交易池（周期选 4 个指数）评分权重优化 + 敏感性测试

目标（与你的描述一致）：
- 总池子：默认 14 个指数（已排除 399673 创业板50）
- 每个周期（季度/每月）开始选 4 个指数作为“交易池”，周期内不换池，只等待原策略信号触发
- 在“不牺牲年化收益(CAGR)”的前提下，尽量减少交易次数，并控制回撤与换池换手

评分（行业轮动常用的“相对强弱/趋势/流动性/拥挤度/风险”多因子）：
- poshold:   POSITION_OPT_HOLD 的滚动均值（趋势/持仓状态持续性）
- mom120:    120日动量（close 的 pct_change(120)）
- mom20:     20日动量（捕捉近期强弱）
- liquidity: LIQUIDITY_SCORE 的滚动均值（流动性/交易便利）
- amt_ratio: 成交额比值 的滚动均值（是否“放量/有参与度”）
- crowding:  CROWDING 的滚动均值（越拥挤越差 -> 反向）
- vol60:     60日波动率（越大越差 -> 反向）

实现口径：
- 交易信号与结果来自 `交易明细_*.xlsx`
- 指标来自 `指数策略/processed_data/*_indicators.csv`
- 事件驱动组合：收益在卖出日一次性结算（无逐日盯市），用于相对对比选池方案。
"""

from __future__ import annotations

import argparse
import glob
import math
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, Iterable, List, Optional, Tuple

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

DEFAULT_CLASSIFICATION_SHEET = "全部指数"


FEATURES = [
    "poshold",
    # POSITION稳定性（围绕原策略信号：POSITION）
    "pos50_share",
    "pos20_share",
    "pos_flip50",
    "mom120",
    "mom20",
    "liquidity",
    "amt_ratio",
    "crowding",
    "vol60",
    # rolling strategy effectiveness (realized trades, no lookahead)
    "str_mean",
    "str_tstat",
    "str_win",
    "str_n",
]

# 越大越好: +1；越小越好: -1（用于分位数方向处理）
FEATURE_DIRECTIONS = {
    "poshold": +1,
    "pos50_share": +1,
    "pos20_share": -1,
    "pos_flip50": -1,
    "mom120": +1,
    "mom20": +1,
    "liquidity": +1,
    "amt_ratio": +1,
    "crowding": -1,
    "vol60": -1,
    "str_mean": +1,
    "str_tstat": +1,
    "str_win": +1,
    "str_n": +1,
}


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
    is_core: bool = False
    open_sell_idx: Optional[int] = None
    open_buy_idx: Optional[int] = None
    open_entry_price: Optional[float] = None
    open_entry_value: Optional[float] = None
    hold_rebalances: int = 0

    @property
    def is_open(self) -> bool:
        return (self.open_sell is not None) or (self.open_sell_idx is not None)


def normalize_index_code(code: object) -> str:
    """
    将指数代码规范化为字符串：
    - 纯数字且长度<6：左侧补零到6位（如 1 -> 000001, 300 -> 000300）
    - 其他：原样转为字符串并strip
    """
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return ""
    s = str(code).strip()
    if not s:
        return ""
    if s.isdigit() and len(s) < 6:
        return s.zfill(6)
    return s


def load_universe_from_effectiveness_xlsx(
    path: str,
    *,
    sheet: str = DEFAULT_CLASSIFICATION_SHEET,
    expect_min: float = 0.7,
    sig_label: str = "有效",
) -> List[str]:
    """
    从“指数有效性分类”Excel中加载候选池：
    - 默认使用 sheet=全部指数
    - 条件：期望值(%) > expect_min 且 显著性分类 == sig_label
    """
    df = pd.read_excel(path, sheet_name=str(sheet), usecols=["指数代码", "期望值(%)", "显著性分类"])
    df["指数代码"] = df["指数代码"].map(normalize_index_code)
    df = df.dropna(subset=["指数代码", "期望值(%)", "显著性分类"]).copy()
    df["期望值(%)"] = pd.to_numeric(df["期望值(%)"], errors="coerce")
    df["显著性分类"] = df["显著性分类"].astype(str)
    df = df.dropna(subset=["期望值(%)"])
    out = df[(df["期望值(%)"] > float(expect_min)) & (df["显著性分类"] == str(sig_label))]["指数代码"].unique().tolist()
    out = [c for c in map(str, out) if c]
    out = sorted(dict.fromkeys(out))
    return out


def build_eligibility_by_rebalance(
    strat_feats_by_date: Dict[pd.Timestamp, pd.DataFrame],
    universe: List[str],
    *,
    min_trades: int,
) -> Dict[pd.Timestamp, set[str]]:
    """
    弱过滤：按“历史交易样本量”做最小门槛（无泄漏，来自已实现交易滚动特征）。
    - min_trades<=0：返回空dict，表示不启用过滤
    - 若某期过滤后太少（< pool需要的自由候选数），由调用方自行回退
    """
    if int(min_trades) <= 0:
        return {}
    threshold = float(math.log1p(int(min_trades)))
    uni = [str(c) for c in universe]
    out: Dict[pd.Timestamp, set[str]] = {}
    for d, feats in strat_feats_by_date.items():
        if feats is None or feats.empty or "str_n" not in feats.columns:
            out[pd.to_datetime(d)] = set(uni)
            continue
        s = pd.to_numeric(feats["str_n"], errors="coerce").reindex(uni)
        eligible = set(s[(s >= threshold) & np.isfinite(s)].index.astype(str))
        out[pd.to_datetime(d)] = eligible
    return out


def _apply_eligibility(
    candidates: List[str],
    eligible_set: Optional[set[str]],
    *,
    min_needed: int,
) -> List[str]:
    if not eligible_set:
        return candidates
    filtered = [c for c in candidates if c in eligible_set]
    if len(filtered) >= int(min_needed):
        return filtered
    return candidates


def fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def compute_mtm_metrics(equity: pd.Series) -> Dict[str, float]:
    equity = pd.to_numeric(equity, errors="coerce").dropna()
    if equity.empty or len(equity) < 2:
        return {
            "total_return": np.nan,
            "cagr": np.nan,
            "max_drawdown": np.nan,
            "calmar": np.nan,
            "ulcer_index": np.nan,
            "max_tuw_days": np.nan,
            "avg_tuw_days": np.nan,
            "recovery_days_from_trough": np.nan,
            "tuw_days_peak_to_recover": np.nan,
        }

    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    days = int((equity.index[-1] - equity.index[0]).days)
    cagr = float((1.0 + total_return) ** (365.25 / days) - 1.0) if days > 0 else np.nan

    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if np.isfinite(cagr) and np.isfinite(max_dd) and max_dd < 0 else np.nan
    ulcer = float(np.sqrt(np.mean(np.square(drawdown.values)))) if len(drawdown) else np.nan

    below = (drawdown < 0).astype(int).values
    tuw_lengths: List[int] = []
    cur = 0
    for v in below:
        if v:
            cur += 1
        else:
            if cur:
                tuw_lengths.append(cur)
                cur = 0
    if cur:
        tuw_lengths.append(cur)

    max_tuw = float(max(tuw_lengths)) if tuw_lengths else 0.0
    avg_tuw = float(np.mean(tuw_lengths)) if tuw_lengths else 0.0

    # recovery for max drawdown event
    trough_date = drawdown.idxmin()
    peak_date = equity.loc[:trough_date].idxmax()
    peak_value = float(equity.loc[peak_date])
    after_trough = equity.loc[trough_date:]
    recovered = after_trough[after_trough >= peak_value]
    if recovered.empty:
        rec_days = np.nan
        tuw_peak_to_rec = np.nan
    else:
        rec_date = recovered.index[0]
        rec_days = float((rec_date - trough_date).days)
        tuw_peak_to_rec = float((rec_date - peak_date).days)

    return {
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "ulcer_index": ulcer,
        "max_tuw_days": max_tuw,
        "avg_tuw_days": avg_tuw,
        "recovery_days_from_trough": rec_days,
        "tuw_days_peak_to_recover": tuw_peak_to_rec,
    }


def find_indicator_file(processed_dir: str, code: str) -> str:
    pattern = os.path.join(processed_dir, f"{code}-*_indicators.csv")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"找不到指数 {code} 的指标文件: {pattern}")
    return matches[0]


def load_indicators(
    processed_dir: str,
    codes: Iterable[str],
    extra_cols: Optional[Iterable[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    读取 `指数策略/processed_data/*_indicators.csv` 的最小必要列，并允许按需加载额外列（用于扩展特征）。

    注意：extra_cols 仅影响“读取哪些列”，不会自动做衍生特征构造；衍生特征由 add_derived_features() 负责。
    """
    need_cols = {
        "date",
        "close",
        "POSITION",
        "POSITION_OPT_HOLD",
        "CROWDING",
        "LIQUIDITY_SCORE",
        "成交额比值",
    }
    if extra_cols:
        for c in extra_cols:
            s = str(c).strip()
            if s:
                need_cols.add(s)

    out: Dict[str, pd.DataFrame] = {}
    for code in codes:
        path = find_indicator_file(processed_dir, code)
        df = pd.read_csv(path, usecols=lambda c: c in need_cols, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")

        # 尽量把非date列转为数值（不存在则忽略）
        for col in list(df.columns):
            if str(col) == "date":
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce")

        out[str(code)] = df
    return out


def add_derived_features(
    indicators: Dict[str, pd.DataFrame],
    smooth_window: int,
    *,
    poshold_source: str = "position_opt_hold",
    position_hold_threshold: float = 50.0,
) -> None:
    bench_close: Optional[pd.Series] = None
    if "000300" in indicators and "close" in indicators["000300"].columns:
        bench_close = pd.to_numeric(indicators["000300"]["close"], errors="coerce")

    for code, df in indicators.items():
        close = df["close"] if "close" in df.columns else pd.Series(index=df.index, dtype=float)
        daily_ret = close.pct_change()

        df["mom120"] = close.pct_change(120)
        df["mom20"] = close.pct_change(20)
        df["vol60"] = daily_ret.rolling(60, min_periods=30).std()

        # relative strength momentum vs HS300 (000300)
        if bench_close is not None:
            b = bench_close.reindex(df.index).ffill()
            rs = close / b.replace(0, np.nan)
            df["rs_mom120"] = rs.pct_change(120)
            df["rs_mom20"] = rs.pct_change(20)
        else:
            df["rs_mom120"] = np.nan
            df["rs_mom20"] = np.nan

        # 平滑类特征（避免单日噪音）
        if str(poshold_source) not in {"position_opt_hold", "position_hold"}:
            raise ValueError("poshold_source must be 'position_opt_hold' or 'position_hold'")

        poshold = None
        if str(poshold_source) == "position_opt_hold":
            if "POSITION_OPT_HOLD" in df.columns:
                poshold = pd.to_numeric(df["POSITION_OPT_HOLD"], errors="coerce")
            elif "POSITION" in df.columns:
                poshold = (pd.to_numeric(df["POSITION"], errors="coerce") >= float(position_hold_threshold)).astype(float)
        else:  # position_hold
            if "POSITION" in df.columns:
                poshold = (pd.to_numeric(df["POSITION"], errors="coerce") >= float(position_hold_threshold)).astype(float)
            elif "POSITION_OPT_HOLD" in df.columns:
                poshold = pd.to_numeric(df["POSITION_OPT_HOLD"], errors="coerce")

        if poshold is None:
            df["poshold"] = np.nan
        else:
            df["poshold"] = poshold.rolling(smooth_window, min_periods=max(1, smooth_window // 2)).mean()

        if "LIQUIDITY_SCORE" in df.columns:
            df["liquidity"] = df["LIQUIDITY_SCORE"].rolling(smooth_window, min_periods=max(1, smooth_window // 2)).mean()
        else:
            df["liquidity"] = np.nan

        if "成交额比值" in df.columns:
            df["amt_ratio"] = df["成交额比值"].rolling(smooth_window, min_periods=max(1, smooth_window // 2)).mean()
        else:
            df["amt_ratio"] = np.nan

        if "CROWDING" in df.columns:
            df["crowding"] = df["CROWDING"].rolling(smooth_window, min_periods=max(1, smooth_window // 2)).mean()
        else:
            df["crowding"] = np.nan

        # POSITION 稳定性（用于降低“状态翻转”带来的高频出击）
        # 季度轮动更关心“过去约一季内是否维持强势”，默认窗口=3*smooth_window（smooth=20 -> 60天）
        pos = pd.to_numeric(df["POSITION"], errors="coerce") if "POSITION" in df.columns else pd.Series(index=df.index, dtype=float)
        pos_window = max(20, int(smooth_window) * 3)
        minp = max(1, pos_window // 2)

        pos_ge50 = (pos >= 50.0).astype(float)
        df["pos50_share"] = pos_ge50.rolling(pos_window, min_periods=minp).mean()

        # POSITION==20 表示落在“20~50中间带”（AA4=20），多为震荡/不确定区间
        pos_eq20 = (pos.sub(20.0).abs() < 1e-9).astype(float)
        df["pos20_share"] = pos_eq20.rolling(pos_window, min_periods=minp).mean()

        # 过去窗口内“强势开关”(>=50) 翻转频率（越高越差）
        flips = pos_ge50.diff().abs()
        df["pos_flip50"] = flips.rolling(pos_window, min_periods=minp).sum() / float(pos_window)


def load_trades(trades_xlsx: str, universe: List[str], *, require_buyday_ohlc: bool = True) -> List[Trade]:
    """
    读取交易明细（由 UI/回测器生成的 buy/sell 事件），并做最小必要清洗。

    重要说明（与你当前的数据问题一致）：
    - 部分指数历史段只有 close，买入日 open/high/low 缺失；这类交易的信号/指标可信度较低。
    - 为避免把“缺失OHLC段”的交易混入训练/回测，默认要求买入日 OHLC 完整。

    Args:
        trades_xlsx: 交易明细 Excel
        universe:    指数代码列表（会做 isin 过滤）
        require_buyday_ohlc: 是否要求买入日 open/high/low/close 全部非空（默认 True）
    """

    wanted = [
        "指数代码",
        "买入日期",
        "卖出日期",
        "最终收益率(%)",
        # buy-day OHLC（两套字段名都尝试读取，尽量兼容旧表）
        "买入日_open",
        "买入日_high",
        "买入日_low",
        "买入日_close",
        "买入日_开盘",
        "买入日_最高",
        "买入日_最低",
        "买入日_收盘",
    ]
    df = pd.read_excel(trades_xlsx, usecols=lambda c: str(c) in set(wanted))

    # minimal required fields
    df = df.dropna(subset=["指数代码", "买入日期", "卖出日期", "最终收益率(%)"]).copy()
    df["指数代码"] = df["指数代码"].map(normalize_index_code)
    df = df[df["指数代码"].isin(set(universe))].copy()

    df["买入日期"] = pd.to_datetime(df["买入日期"], errors="coerce")
    df["卖出日期"] = pd.to_datetime(df["卖出日期"], errors="coerce")
    df["ret"] = pd.to_numeric(df["最终收益率(%)"], errors="coerce").astype(float) / 100.0
    df = df.dropna(subset=["买入日期", "卖出日期", "ret"]).copy()

    if bool(require_buyday_ohlc):
        # coalesce: prefer english cols, fallback to chinese cols if present
        def _col(name: str) -> pd.Series:
            if name not in df.columns:
                return pd.Series(np.nan, index=df.index, dtype=float)
            return pd.to_numeric(df[name], errors="coerce")

        open_en = _col("买入日_open")
        high_en = _col("买入日_high")
        low_en = _col("买入日_low")
        close_en = _col("买入日_close")

        open_cn = _col("买入日_开盘")
        high_cn = _col("买入日_最高")
        low_cn = _col("买入日_最低")
        close_cn = _col("买入日_收盘")

        open_ = open_en.fillna(open_cn)
        high_ = high_en.fillna(high_cn)
        low_ = low_en.fillna(low_cn)
        close_ = close_en.fillna(close_cn)

        df = df[np.isfinite(open_) & np.isfinite(high_) & np.isfinite(low_) & np.isfinite(close_)].copy()

    trades: List[Trade] = []
    for _, row in df.iterrows():
        trades.append(
            Trade(
                code=str(row["指数代码"]),
                buy=pd.to_datetime(row["买入日期"]),
                sell=pd.to_datetime(row["卖出日期"]),
                factor=float(1.0 + float(row["ret"])),
            )
        )
    trades.sort(key=lambda t: (t.buy, t.sell, t.code))
    return trades


def build_trade_lookup(trades: List[Trade]) -> Dict[Tuple[str, pd.Timestamp], Trade]:
    lookup: Dict[Tuple[str, pd.Timestamp], Trade] = {}
    for t in trades:
        key = (t.code, t.buy)
        if key not in lookup:
            lookup[key] = t
    return lookup


def build_trade_lookup_idx(
    trades: List[Trade],
    date_to_idx: Dict[pd.Timestamp, int],
) -> Dict[Tuple[str, int], Tuple[int, float]]:
    out: Dict[Tuple[str, int], Tuple[int, float]] = {}
    for t in trades:
        bi = date_to_idx.get(pd.to_datetime(t.buy))
        si = date_to_idx.get(pd.to_datetime(t.sell))
        if bi is None or si is None:
            continue
        key = (str(t.code), int(bi))
        if key not in out:
            out[key] = (int(si), float(t.factor))
    return out


def build_close_matrix(
    indicators: Dict[str, pd.DataFrame],
    calendar: List[pd.Timestamp],
    codes: Iterable[str],
) -> Dict[str, np.ndarray]:
    cal_index = pd.to_datetime(calendar)
    out: Dict[str, np.ndarray] = {}
    for code in codes:
        df = indicators[str(code)]
        if "close" not in df.columns:
            raise ValueError(f"{code} 指标数据缺少 close 列，无法做MTM回测")
        close = pd.to_numeric(df["close"], errors="coerce")
        aligned = close.reindex(cal_index).ffill()
        out[str(code)] = aligned.to_numpy(dtype=float)
    return out


def compute_strategy_features_by_rebalance(
    trades: List[Trade],
    rebalance_dates: List[pd.Timestamp],
    universe: List[str],
    lookback_days: int = 504,
    shrink_k: float = 10.0,
    min_trades: int = 5,
) -> Dict[pd.Timestamp, pd.DataFrame]:
    """
    用“已实现”的历史交易（按卖出日 < rebalance_date）构建滚动策略有效性特征。

    特征：
    - str_mean:  收缩后的平均单笔收益
    - str_tstat: 平均收益的t-stat（小样本置0）
    - str_win:   胜率后验均值（Beta(1,1)）
    - str_n:     log(1+n)（样本数量信息）
    """
    if lookback_days <= 0:
        empty = pd.DataFrame(index=pd.Index(universe, name="code"), columns=["str_mean", "str_tstat", "str_win", "str_n"])
        return {pd.to_datetime(d): empty.copy() for d in rebalance_dates}

    df = pd.DataFrame(
        [
            {
                "code": str(t.code),
                "sell": pd.to_datetime(t.sell),
                "ret": float(t.factor) - 1.0,
            }
            for t in trades
            if str(t.code) in set(universe)
        ]
    )
    if df.empty:
        empty = pd.DataFrame(index=pd.Index(universe, name="code"), columns=["str_mean", "str_tstat", "str_win", "str_n"])
        return {pd.to_datetime(d): empty.copy() for d in rebalance_dates}

    df = df.dropna(subset=["code", "sell", "ret"]).copy()
    df["ret"] = pd.to_numeric(df["ret"], errors="coerce")
    df = df.dropna(subset=["ret"])

    out: Dict[pd.Timestamp, pd.DataFrame] = {}
    uni_set = set(universe)

    for d in rebalance_dates:
        d = pd.to_datetime(d)
        start = d - pd.Timedelta(days=int(lookback_days))
        window = df[(df["sell"] < d) & (df["sell"] >= start)]

        global_mean = float(window["ret"].mean()) if not window.empty else 0.0

        rows = []
        for code in universe:
            sub = window[window["code"] == str(code)]
            n = int(len(sub))
            if n <= 0:
                rows.append({"code": str(code), "str_mean": global_mean, "str_tstat": 0.0, "str_win": 0.5, "str_n": 0.0})
                continue

            mean_raw = float(sub["ret"].mean())
            std = float(sub["ret"].std(ddof=1)) if n >= 2 else 0.0
            mean_shrunk = (n / (n + shrink_k)) * mean_raw + (shrink_k / (n + shrink_k)) * global_mean

            wins = int((sub["ret"] > 0).sum())
            win_post = float((wins + 1.0) / (n + 2.0))

            if n < int(min_trades) or std <= 0 or not np.isfinite(std):
                tstat = 0.0
            else:
                tstat = float(mean_shrunk / (std / math.sqrt(n)))
                tstat = float(np.clip(tstat, -8.0, 8.0))

            rows.append(
                {
                    "code": str(code),
                    "str_mean": float(mean_shrunk),
                    "str_tstat": float(tstat),
                    "str_win": float(win_post),
                    "str_n": float(math.log1p(n)),
                }
            )

        feats = pd.DataFrame(rows).set_index("code")
        feats = feats.reindex(list(uni_set)).reindex(universe)
        out[d] = feats

    return out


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


def _period_key(d: pd.Timestamp, frequency: str) -> Tuple[int, int]:
    if frequency == "monthly":
        return (int(d.year), int(d.month))
    if frequency == "quarterly":
        return (int(d.year), int((d.month - 1) // 3 + 1))
    raise ValueError("frequency must be monthly or quarterly")


def build_period_start_to_decision(
    master_dates: List[pd.Timestamp],
    frequency: str,
    timing: str,
) -> Dict[pd.Timestamp, pd.Timestamp]:
    """
    构造“周期起始日 -> 决策日(asof)”的映射。

    - timing=period_start: 决策日=起始日（等价“周期首日盘前已知”口径）
    - timing=period_end:   决策日=上个周期最后一个交易日收盘后（用于“季度末收盘知道下季度标的”）
    """
    if timing not in {"period_start", "period_end"}:
        raise ValueError("timing must be period_start or period_end")
    if not master_dates:
        return {}

    master = [pd.to_datetime(d) for d in master_dates]
    master = sorted(pd.to_datetime(pd.Index(master).unique()).tolist())

    start_to_decision: Dict[pd.Timestamp, pd.Timestamp] = {}
    last_key: Optional[Tuple[int, int]] = None
    prev_date: Optional[pd.Timestamp] = None
    for d in master:
        key = _period_key(d, frequency)
        if key != last_key:
            if timing == "period_start":
                start_to_decision[d] = d
            else:
                # period_end: 上一周期最后一个交易日（prev_date）作为决策日；若不存在则退化为本日
                start_to_decision[d] = prev_date if prev_date is not None else d
            last_key = key
        prev_date = d
    return start_to_decision


def last_available(df: pd.DataFrame, asof: pd.Timestamp) -> Optional[pd.Timestamp]:
    if asof in df.index:
        return asof
    loc = df.index.searchsorted(asof, side="right") - 1
    if loc < 0:
        return None
    return df.index[int(loc)]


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


def _passes_corr(code: str, chosen: List[str], corr: Optional[pd.DataFrame], threshold: float) -> bool:
    if corr is None or not chosen or code not in corr.columns:
        return True
    for c in chosen:
        if c in corr.columns:
            v = float(corr.loc[code, c])
            if np.isfinite(v) and v > threshold:
                return False
    return True


def select_with_buffer(
    scores: Dict[str, float],
    k: int,
    locked: List[str],
    prev_free: List[str],
    corr: Optional[pd.DataFrame],
    corr_threshold: float,
    buffer: int,
    corr_skip: Optional[set[str]] = None,
    corr_anchor: Optional[List[str]] = None,
    score_keep_delta: float = 0.0,
    keep_bonus: float = 0.0,
) -> List[str]:
    chosen: List[str] = list(locked)
    bonus = float(keep_bonus)
    if np.isfinite(bonus) and abs(bonus) > 1e-12 and prev_free:
        bonus_set = set(str(c) for c in prev_free if str(c).strip())
        scores_adj: Dict[str, float] = {}
        for code, sc in scores.items():
            try:
                v = float(sc)
            except Exception:
                continue
            if not np.isfinite(v):
                continue
            c = str(code)
            scores_adj[c] = v + (bonus if c in bonus_set else 0.0)
    else:
        scores_adj = {}
        for code, sc in scores.items():
            try:
                v = float(sc)
            except Exception:
                continue
            if not np.isfinite(v):
                continue
            scores_adj[str(code)] = v

    ordered = sorted(scores_adj.items(), key=lambda x: x[1], reverse=True)
    top_codes = [c for c, _ in ordered]

    top_keep_set = set(top_codes[: max(k + buffer, k)])
    score_k = float(ordered[min(max(k, 1) - 1, len(ordered) - 1)][1]) if ordered else -1e18

    # 先尽量保留原来的 free 代码（降低“无意义换池”）
    for code in prev_free:
        if code in chosen:
            continue
        if code not in top_keep_set:
            # 允许“分差门槛”保留：即便跌出Top(k+buffer)，但分数离Topk边界不远也可保留（更粘，换池更少）
            if float(score_keep_delta) <= 0:
                continue
            sc = float(scores_adj.get(code, -1e18))
            if (not np.isfinite(sc)) or (sc < score_k - float(score_keep_delta)):
                continue
        if len(chosen) >= k:
            break
        chosen_for_corr = [c for c in chosen if not (corr_skip and c in corr_skip)]
        if corr_anchor:
            chosen_for_corr.extend([c for c in corr_anchor if not (corr_skip and c in corr_skip)])
        if _passes_corr(code, chosen_for_corr, corr, corr_threshold):
            chosen.append(code)

    # 再用分数从高到低补齐
    for code, _ in ordered:
        if code in chosen:
            continue
        if len(chosen) >= k:
            break
        chosen_for_corr = [c for c in chosen if not (corr_skip and c in corr_skip)]
        if corr_anchor:
            chosen_for_corr.extend([c for c in corr_anchor if not (corr_skip and c in corr_skip)])
        if _passes_corr(code, chosen_for_corr, corr, corr_threshold):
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


def snapshot_features(
    indicators: Dict[str, pd.DataFrame],
    asof: pd.Timestamp,
    codes: Iterable[str],
    features: List[str],
) -> pd.DataFrame:
    rows = []
    for code in codes:
        df = indicators[code]
        d = last_available(df, asof)
        if d is None:
            continue
        row = {"code": code}
        for f in features:
            try:
                row[f] = float(df.at[d, f])
            except Exception:
                row[f] = np.nan
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["code"] + features).set_index("code")
    snap = pd.DataFrame(rows).set_index("code")
    snap = snap.replace([np.inf, -np.inf], np.nan)
    return snap


def rank_cross_section(snap: pd.DataFrame, directions: Dict[str, int]) -> pd.DataFrame:
    ranked = pd.DataFrame(index=snap.index)
    for f in snap.columns:
        s = pd.to_numeric(snap[f], errors="coerce")
        s = s.replace([np.inf, -np.inf], np.nan)
        valid = s.dropna()
        if len(valid) < 2:
            ranked[f] = np.nan
            continue
        # rank -> [0,1]
        r = valid.rank(method="average", ascending=True)
        pct = (r - 1.0) / (len(valid) - 1.0)
        if directions.get(f, +1) < 0:
            pct = 1.0 - pct
        ranked[f] = pct.reindex(s.index)
    return ranked


def weighted_score(ranked: pd.DataFrame, weights: Dict[str, float]) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for code in ranked.index:
        num = 0.0
        den = 0.0
        for f, w in weights.items():
            if w <= 0:
                continue
            v = ranked.at[code, f] if f in ranked.columns else np.nan
            if pd.isna(v):
                continue
            num += float(w) * float(v)
            den += float(w)
        if den > 0:
            scores[str(code)] = num / den
    return scores


def weighted_score_with_coverage(ranked: pd.DataFrame, weights: Dict[str, float]) -> pd.DataFrame:
    """
    计算每个 code 的加权得分，并返回“有效权重覆盖率（0~1）”。

    coverage 的含义：该 code 在横截面rank中，非NaN特征所覆盖的权重占比。
    """
    w_pos = {str(k): float(v) for k, v in (weights or {}).items() if float(v) > 0}
    total_w = float(sum(w_pos.values())) if w_pos else 0.0
    if total_w <= 0:
        total_w = 1.0

    rows = []
    for code in ranked.index:
        num = 0.0
        den = 0.0
        for f, w in w_pos.items():
            if f not in ranked.columns:
                continue
            v = ranked.at[code, f]
            if pd.isna(v):
                continue
            num += float(w) * float(v)
            den += float(w)
        score = float(num / den) if den > 0 else np.nan
        rows.append({"code": str(code), "score": score, "coverage": float(den / total_w)})

    return pd.DataFrame(rows).set_index("code")


def build_topk_eligibility_by_rebalance(
    *,
    indicators: Dict[str, pd.DataFrame],
    ranked_by_rebalance: Dict[pd.Timestamp, pd.DataFrame],
    universe: List[str],
    weights: Dict[str, float],
    topk: int,
    max_stale_days: int = 10,
    min_score_coverage: float = 0.6,
    min_close_obs: int = 252,
) -> Dict[pd.Timestamp, set[str]]:
    """
    动态候选池（TopK）：
    - 每个决策日(asof)按横截面打分取TopK，作为该期“可选指数集合”（弱过滤）。
    - 仅使用当期已知指标（ranked_by_rebalance 基于 snapshot_features + 已实现交易滚动特征）。

    过滤（避免“数据断点/缺列/过期数据”导致的伪优）：
    - max_stale_days: 指标最后日期距 asof 超过该天数则剔除（0=不检查）
    - min_score_coverage: score 有效权重覆盖率下限（0=不检查）
    - min_close_obs: 历史收盘价最小样本数（0=不检查）
    """
    if int(topk) <= 0:
        return {}
    uni = [str(c) for c in universe]
    w = normalize_weights({str(k): float(v) for k, v in (weights or {}).items()})

    out: Dict[pd.Timestamp, set[str]] = {}

    def _has_fresh_data(code: str, asof: pd.Timestamp) -> Optional[pd.Timestamp]:
        df = indicators.get(str(code))
        if df is None or df.empty:
            return None
        d = last_available(df, asof)
        if d is None:
            return None
        if int(max_stale_days) > 0:
            gap = int((pd.to_datetime(asof) - pd.to_datetime(d)).days)
            if gap > int(max_stale_days):
                return None
        if int(min_close_obs) > 0:
            if "close" not in df.columns:
                return None
            close = pd.to_numeric(df.loc[:d, "close"], errors="coerce").dropna()
            if int(len(close)) < int(min_close_obs):
                return None
        return pd.to_datetime(d)

    min_needed = min(int(topk), 4)  # 至少保证能选出 4 只

    for asof, ranked in ranked_by_rebalance.items():
        asof_ts = pd.to_datetime(asof)
        ranked_all = ranked.reindex(uni)
        score_df = weighted_score_with_coverage(ranked_all, w).dropna(subset=["score"]).copy()
        if score_df.empty:
            out[asof_ts] = set()
            continue
        score_df = score_df.sort_values("score", ascending=False)

        chosen: List[str] = []

        # pass1: coverage + stale + close
        for code, row in score_df.iterrows():
            cov = float(row.get("coverage", 0.0))
            if float(min_score_coverage) > 0 and cov < float(min_score_coverage):
                continue
            if _has_fresh_data(str(code), asof_ts) is None:
                continue
            chosen.append(str(code))
            if len(chosen) >= int(topk):
                break

        # pass2: relax coverage/min_close（但仍保证不使用“过期数据”）
        if len(chosen) < min_needed:
            chosen2: List[str] = []
            for code in score_df.index.astype(str).tolist():
                if code in chosen2:
                    continue
                df = indicators.get(code)
                if df is None or df.empty:
                    continue
                d = last_available(df, asof_ts)
                if d is None:
                    continue
                if int(max_stale_days) > 0:
                    gap = int((pd.to_datetime(asof_ts) - pd.to_datetime(d)).days)
                    if gap > int(max_stale_days):
                        continue
                chosen2.append(code)
                if len(chosen2) >= int(topk):
                    break
            chosen = chosen2

        # last resort: just take top score codes (可能包含“过期数据”，但确保流程不崩溃)
        if len(chosen) < min_needed:
            chosen = score_df.index.astype(str).tolist()[: int(topk)]

        out[asof_ts] = set(chosen)

    return out


def build_effectiveness_topk_eligibility_by_rebalance(
    *,
    indicators: Dict[str, pd.DataFrame],
    strat_feats_by_rebalance: Dict[pd.Timestamp, pd.DataFrame],
    universe: List[str],
    topk: int,
    min_trades: int = 15,
    min_expect: float = 0.007,
    min_tstat: float = 2.0,
    max_stale_days: int = 10,
    min_close_obs: int = 252,
) -> Dict[pd.Timestamp, set[str]]:
    """
    动态候选池（TopK）—“策略有效性”版本：
    - 只使用滚动“已实现交易”统计（str_*），避免用全样本挑出静态Uxx导致未来信息。
    - 用近 N 年（由 compute_strategy_features_by_rebalance 的 lookback_days 决定）内的交易表现过滤：
      - 期望(单笔均值) >= min_expect
      - 显著性近似：tstat >= min_tstat
      - 样本量 >= min_trades

    当过滤后不足以选满 TopK，会按放宽阈值的顺序回退（仍要求样本量>=min_trades）。
    """
    if int(topk) <= 0:
        return {}
    uni = [str(c) for c in universe]
    thr_n = float(math.log1p(int(min_trades))) if int(min_trades) > 0 else 0.0
    min_needed = min(int(topk), 4)

    def _has_fresh_data(code: str, asof: pd.Timestamp) -> bool:
        df = indicators.get(str(code))
        if df is None or df.empty:
            return False
        d = last_available(df, asof)
        if d is None:
            return False
        if int(max_stale_days) > 0:
            gap = int((pd.to_datetime(asof) - pd.to_datetime(d)).days)
            if gap > int(max_stale_days):
                return False
        if int(min_close_obs) > 0:
            if "close" not in df.columns:
                return False
            close = pd.to_numeric(df.loc[:d, "close"], errors="coerce").dropna()
            if int(len(close)) < int(min_close_obs):
                return False
        return True

    # (expect_thr, tstat_thr) fallback ladder
    ladder = [
        (float(min_expect), float(min_tstat)),
        (float(min_expect), 1.5),
        (float(min_expect), 1.0),
        (float(min_expect), 0.0),
        (0.0, 0.0),
    ]

    out: Dict[pd.Timestamp, set[str]] = {}
    for asof, feats in strat_feats_by_rebalance.items():
        asof_ts = pd.to_datetime(asof)
        if feats is None or feats.empty:
            out[asof_ts] = set()
            continue
        f = feats.reindex(uni).copy()
        for col in ["str_mean", "str_tstat", "str_win", "str_n"]:
            if col in f.columns:
                f[col] = pd.to_numeric(f[col], errors="coerce")

        base = f.dropna(subset=["str_mean", "str_tstat", "str_n"]).copy()
        if thr_n > 0:
            base = base[base["str_n"] >= thr_n]

        chosen: List[str] = []
        for e_thr, t_thr in ladder:
            sub = base[(base["str_mean"] >= float(e_thr)) & (base["str_tstat"] >= float(t_thr))].copy()
            if sub.empty:
                continue
            sub = sub.sort_values(["str_mean", "str_tstat"], ascending=[False, False])
            chosen = []
            for code in sub.index.astype(str).tolist():
                if not _has_fresh_data(code, asof_ts):
                    continue
                chosen.append(code)
                if len(chosen) >= int(topk):
                    break
            if len(chosen) >= min_needed:
                break

        if len(chosen) < min_needed:
            # fallback: just take top by str_mean (still requires min_trades)
            sub = base.sort_values(["str_mean", "str_tstat"], ascending=[False, False])
            chosen = []
            for code in sub.index.astype(str).tolist():
                if not _has_fresh_data(code, asof_ts):
                    continue
                chosen.append(code)
                if len(chosen) >= int(topk):
                    break

        out[asof_ts] = set(chosen)

    return out


def build_effectiveness_rank_topk_eligibility_by_rebalance(
    *,
    indicators: Dict[str, pd.DataFrame],
    strat_feats_by_rebalance: Dict[pd.Timestamp, pd.DataFrame],
    universe: List[str],
    topk: int,
    min_trades: int = 10,
    w_mean: float = 0.4,
    w_tstat: float = 0.3,
    w_win: float = 0.2,
    w_n: float = 0.1,
    max_stale_days: int = 10,
    min_close_obs: int = 252,
) -> Dict[pd.Timestamp, set[str]]:
    """
    动态候选池（TopK）—“策略有效性综合评分”版本（弱过滤）：

    思路：
    - 不做硬阈值（避免候选池忽大忽小导致过拟合/不稳定）
    - 在每个决策日(asof)，对滚动策略有效性 raw 特征（str_mean/str_tstat/str_win/str_n）
      做横截面 rank（0~1），加权求和得到 effectiveness_score
    - 取 TopK 作为当期候选池，再交给轮动选 4 的逻辑（buffer/corr/min_hold 等）
    """
    if int(topk) <= 0:
        return {}
    uni = [str(c) for c in universe]
    thr_n = float(math.log1p(int(min_trades))) if int(min_trades) > 0 else 0.0
    min_needed = min(int(topk), 4)

    weights = {
        "str_mean": float(w_mean),
        "str_tstat": float(w_tstat),
        "str_win": float(w_win),
        "str_n": float(w_n),
    }
    total = sum(max(0.0, v) for v in weights.values())
    if total <= 0:
        weights = {"str_mean": 0.4, "str_tstat": 0.3, "str_win": 0.2, "str_n": 0.1}
        total = 1.0
    weights = {k: max(0.0, v) / total for k, v in weights.items()}

    def _has_fresh_data(code: str, asof: pd.Timestamp) -> bool:
        df = indicators.get(str(code))
        if df is None or df.empty:
            return False
        d = last_available(df, asof)
        if d is None:
            return False
        if int(max_stale_days) > 0:
            gap = int((pd.to_datetime(asof) - pd.to_datetime(d)).days)
            if gap > int(max_stale_days):
                return False
        if int(min_close_obs) > 0:
            if "close" not in df.columns:
                return False
            close = pd.to_numeric(df.loc[:d, "close"], errors="coerce").dropna()
            if int(len(close)) < int(min_close_obs):
                return False
        return True

    out: Dict[pd.Timestamp, set[str]] = {}
    for asof, feats in strat_feats_by_rebalance.items():
        asof_ts = pd.to_datetime(asof)
        if feats is None or feats.empty:
            out[asof_ts] = set()
            continue
        f = feats.reindex(uni).copy()
        for col in ["str_mean", "str_tstat", "str_win", "str_n"]:
            if col in f.columns:
                f[col] = pd.to_numeric(f[col], errors="coerce")

        base = f.dropna(subset=["str_mean", "str_tstat", "str_win", "str_n"]).copy()
        if thr_n > 0:
            base = base[base["str_n"] >= thr_n]

        # 若过滤后太少，则逐步放宽 min_trades（只用于“填满TopK”，不改变其它特征口径）
        if len(base) < min_needed and int(min_trades) > 0:
            for relax in [5, 0]:
                thr2 = float(math.log1p(int(relax))) if int(relax) > 0 else 0.0
                base2 = f.dropna(subset=["str_mean", "str_tstat", "str_win", "str_n"]).copy()
                if thr2 > 0:
                    base2 = base2[base2["str_n"] >= thr2]
                if len(base2) >= min_needed:
                    base = base2
                    break

        if base.empty:
            out[asof_ts] = set()
            continue

        # cross-section rank -> [0,1]
        score = pd.Series(0.0, index=base.index, dtype=float)
        for col, w in weights.items():
            s = pd.to_numeric(base[col], errors="coerce").dropna()
            if len(s) < 2 or w <= 0:
                continue
            r = s.rank(method="average", ascending=True)
            pct = (r - 1.0) / (len(s) - 1.0)
            score.loc[pct.index] += float(w) * pct

        # sort by effectiveness_score desc
        ordered = score.sort_values(ascending=False)
        chosen: List[str] = []
        for code in ordered.index.astype(str).tolist():
            if not _has_fresh_data(code, asof_ts):
                continue
            chosen.append(code)
            if len(chosen) >= int(topk):
                break

        out[asof_ts] = set(chosen)

    return out


def build_effectiveness_rank_mw_topk_eligibility_by_rebalance(
    *,
    indicators: Dict[str, pd.DataFrame],
    strat_feats_long_by_rebalance: Dict[pd.Timestamp, pd.DataFrame],
    universe: List[str],
    topk: int,
    # effectiveness component (str_*) weights
    w_mean: float = 0.4,
    w_tstat: float = 0.3,
    w_win: float = 0.2,
    w_n: float = 0.1,
    # long window (already computed) min trades threshold for candidate pool eligibility (soft, with fallback fill)
    min_trades_long: int = 10,
    # short windows (computed from realized trades, sell < asof)
    short_lookback_days: Optional[List[int]] = None,
    trades_for_short: Optional[List[Trade]] = None,
    short_shrink_k: float = 10.0,
    short_min_trades_tstat: int = 5,
    # short window min trades threshold (soft, missing -> fallback to long)
    min_trades_short: int = 3,
    short_agg: str = "mean",  # "mean" | "max"
    # combine
    w_long_score: float = 0.7,
    w_short_score: float = 0.3,
    w_delta_score: float = 0.0,
    w_long_score_by_rebalance: Optional[Dict[pd.Timestamp, float]] = None,
    w_short_score_by_rebalance: Optional[Dict[pd.Timestamp, float]] = None,
    w_delta_score_by_rebalance: Optional[Dict[pd.Timestamp, float]] = None,
    # data freshness filters
    max_stale_days: int = 10,
    min_close_obs: int = 252,
    # optional cache: precomputed short-window strat feats by lookback_days
    # {lookback_days -> {rebalance_date -> feats_df}}
    short_strat_feats_by_lb: Optional[Dict[int, Dict[pd.Timestamp, pd.DataFrame]]] = None,
) -> Dict[pd.Timestamp, set[str]]:
    """
    动态候选池（TopK）— effectiveness_rank 的多窗口版本（长窗+短窗）：

    - 长窗：使用预先计算好的 strat_feats_long_by_rebalance（例如 3年滚动）
    - 短窗：在每个决策日(asof)，仅用 sell<asof 的已实现交易，按短 lookback_days 计算 str_*；
            多个短窗可聚合（mean/max）
    - 组合：score = w_long*score_long + w_short*score_short + w_delta*(score_short-score_long)
      若短窗样本不足（min_trades_short），则短窗记为缺失，回退使用长窗（delta=0）。
    - 可选：w_long/w_short/w_delta 可按决策日动态变化（*_by_rebalance），用于“宏观门控”之类的低自由度调参。

    目的：
    - 保留“长期适配性”（避免短期噪声导致候选池剧烈换手）
    - 引入“近期有效性变化”（让候选池更贴合当下市场）
    """
    if int(topk) <= 0:
        return {}

    uni = [str(c) for c in universe]
    if not uni:
        return {}

    weights = {"str_mean": float(w_mean), "str_tstat": float(w_tstat), "str_win": float(w_win), "str_n": float(w_n)}
    tot = float(sum(max(0.0, v) for v in weights.values()))
    if tot <= 0:
        weights = {"str_mean": 0.4, "str_tstat": 0.3, "str_win": 0.2, "str_n": 0.1}
        tot = 1.0
    weights = {k: max(0.0, float(v)) / tot for k, v in weights.items()}

    w_long_score = float(np.clip(float(w_long_score), 0.0, 1.0))
    w_short_score = float(np.clip(float(w_short_score), 0.0, 1.0))
    w_delta_score = float(np.clip(float(w_delta_score), -1.0, 1.0))
    if (w_long_score + w_short_score) <= 0 and w_delta_score == 0:
        w_long_score = 1.0

    min_needed = min(int(topk), 4)

    def _has_fresh_data(code: str, asof: pd.Timestamp) -> bool:
        df = indicators.get(str(code))
        if df is None or df.empty:
            return False
        d = last_available(df, asof)
        if d is None:
            return False
        if int(max_stale_days) > 0:
            gap = int((pd.to_datetime(asof) - pd.to_datetime(d)).days)
            if gap > int(max_stale_days):
                return False
        if int(min_close_obs) > 0:
            if "close" not in df.columns:
                return False
            close = pd.to_numeric(df.loc[:d, "close"], errors="coerce").dropna()
            if int(len(close)) < int(min_close_obs):
                return False
        return True

    def _eff_rank_score_from_feats(feats: pd.DataFrame, min_trades: int) -> pd.Series:
        if feats is None or feats.empty:
            return pd.Series(dtype=float)
        f = feats.reindex(uni).copy()
        for col in ["str_mean", "str_tstat", "str_win", "str_n"]:
            if col in f.columns:
                f[col] = pd.to_numeric(f[col], errors="coerce")
        base = f.dropna(subset=["str_mean", "str_tstat", "str_win", "str_n"]).copy()

        thr_n = float(math.log1p(int(min_trades))) if int(min_trades) > 0 else 0.0
        if thr_n > 0:
            base = base[pd.to_numeric(base["str_n"], errors="coerce") >= thr_n]

        # 若过滤后太少，则逐步放宽（用于“填满TopK/可用评分”）
        if len(base) < min_needed and int(min_trades) > 0:
            for relax in [5, 0]:
                thr2 = float(math.log1p(int(relax))) if int(relax) > 0 else 0.0
                base2 = f.dropna(subset=["str_mean", "str_tstat", "str_win", "str_n"]).copy()
                if thr2 > 0:
                    base2 = base2[pd.to_numeric(base2["str_n"], errors="coerce") >= thr2]
                if len(base2) >= min_needed:
                    base = base2
                    break

        if base.empty:
            return pd.Series(dtype=float)

        score = pd.Series(0.0, index=base.index, dtype=float)
        for col, w in weights.items():
            if w <= 0:
                continue
            s = pd.to_numeric(base[col], errors="coerce").dropna()
            if len(s) < 2:
                continue
            r = s.rank(method="average", ascending=True)
            pct = (r - 1.0) / (len(s) - 1.0)
            score.loc[pct.index] += float(w) * pct
        return score.astype(float)

    # prepare short window strat_feats if needed (allow caller-provided cache)
    raw_short_lbs = short_lookback_days
    if raw_short_lbs is None and short_strat_feats_by_lb:
        raw_short_lbs = list(short_strat_feats_by_lb.keys())
    short_lookback_days = [int(x) for x in (raw_short_lbs or []) if int(x) > 0]
    short_lookback_days = sorted(dict.fromkeys(short_lookback_days))
    short_lb_set = set(short_lookback_days)

    short_feats_by_lb: Dict[int, Dict[pd.Timestamp, pd.DataFrame]] = {}
    if short_strat_feats_by_lb:
        for lb, feats_by_date in short_strat_feats_by_lb.items():
            try:
                lb_i = int(lb)
            except Exception:
                continue
            if lb_i <= 0:
                continue
            if short_lb_set and lb_i not in short_lb_set:
                continue
            if not feats_by_date:
                continue
            short_feats_by_lb[lb_i] = {pd.to_datetime(k): v for k, v in feats_by_date.items()}

    if short_lookback_days:
        missing = [int(lb) for lb in short_lookback_days if int(lb) not in short_feats_by_lb]
        if missing:
            if trades_for_short is None:
                raise ValueError("需要 trades_for_short 或 short_strat_feats_by_lb 来计算短窗口 str_* 特征")
            decision_dates = sorted(pd.to_datetime(pd.Index(list(strat_feats_long_by_rebalance.keys()))).unique().tolist())
            for lb in missing:
                short_feats_by_lb[int(lb)] = compute_strategy_features_by_rebalance(
                    trades=trades_for_short,
                    rebalance_dates=decision_dates,
                    universe=uni,
                    lookback_days=int(lb),
                    shrink_k=float(short_shrink_k),
                    min_trades=int(short_min_trades_tstat),
                )

    out: Dict[pd.Timestamp, set[str]] = {}
    w_long_map = {pd.to_datetime(k): float(v) for k, v in (w_long_score_by_rebalance or {}).items()}
    w_short_map = {pd.to_datetime(k): float(v) for k, v in (w_short_score_by_rebalance or {}).items()}
    w_delta_map = {pd.to_datetime(k): float(v) for k, v in (w_delta_score_by_rebalance or {}).items()}
    for asof, feats_long in strat_feats_long_by_rebalance.items():
        asof_ts = pd.to_datetime(asof)

        score_long = _eff_rank_score_from_feats(feats_long, int(min_trades_long)).reindex(uni)
        # fallback long (no min_trades) for missing
        score_long_fallback = _eff_rank_score_from_feats(feats_long, 0).reindex(uni)
        score_long = score_long.fillna(score_long_fallback)

        score_short_agg = pd.Series(np.nan, index=pd.Index(uni, name="code"), dtype=float)
        if short_feats_by_lb:
            scores_cols = []
            for lb, feats_by_date in short_feats_by_lb.items():
                feats_s = feats_by_date.get(asof_ts)
                if feats_s is None or feats_s.empty:
                    continue
                s = _eff_rank_score_from_feats(feats_s, int(min_trades_short)).reindex(uni)
                scores_cols.append(s.rename(f"short_{lb}"))
            if scores_cols:
                mat = pd.concat(scores_cols, axis=1)
                if str(short_agg).lower() == "max":
                    score_short_agg = mat.max(axis=1, skipna=True)
                else:
                    score_short_agg = mat.mean(axis=1, skipna=True)

        # missing short -> fallback to long (delta=0)
        short_eff = score_short_agg.copy()
        short_eff = short_eff.where(np.isfinite(short_eff), score_long)
        delta = (short_eff - score_long).astype(float)
        # 如果原本短窗缺失，则 delta=0
        delta = delta.where(np.isfinite(score_short_agg), 0.0)

        wl = float(w_long_map.get(asof_ts, w_long_score))
        ws = float(w_short_map.get(asof_ts, w_short_score))
        wd = float(w_delta_map.get(asof_ts, w_delta_score))
        wl = float(np.clip(wl, 0.0, 1.0))
        ws = float(np.clip(ws, 0.0, 1.0))
        wd = float(np.clip(wd, -1.0, 1.0))
        if (wl + ws) <= 0 and wd == 0:
            wl = 1.0

        combined = (wl * score_long) + (ws * short_eff) + (wd * delta)
        combined = combined.replace([np.inf, -np.inf], np.nan)

        ordered = combined.dropna().sort_values(ascending=False)
        chosen: List[str] = []
        for code in ordered.index.astype(str).tolist():
            if not _has_fresh_data(code, asof_ts):
                continue
            chosen.append(code)
            if len(chosen) >= int(topk):
                break

        out[asof_ts] = set(chosen)

    return out


def build_hybrid_eff_mom_topk_eligibility_by_rebalance(
    *,
    indicators: Dict[str, pd.DataFrame],
    ranked_by_rebalance: Dict[pd.Timestamp, pd.DataFrame],
    universe: List[str],
    topk: int,
    w_eff: float = 0.65,
    # effectiveness component (str_*) weights
    eff_w_mean: float = 0.4,
    eff_w_tstat: float = 0.3,
    eff_w_win: float = 0.2,
    eff_w_n: float = 0.1,
    # momentum/trend component weights
    mom_w_120: float = 0.5,
    mom_w_20: float = 0.3,
    mom_w_poshold: float = 0.2,
    min_trades: int = 10,
    max_stale_days: int = 10,
    min_close_obs: int = 252,
) -> Dict[pd.Timestamp, set[str]]:
    """
    动态候选池（TopK）— Hybrid（信号有效性 + 当前动量/趋势）：

    - effectiveness_score：使用 str_* 的横截面 rank 加权（稳定性/可解释性）
    - momentum_score：使用 mom120/mom20/poshold 的横截面 rank 加权（更贴近行业轮动“当下强弱”）
    - hybrid_score = w_eff * effectiveness_score + (1-w_eff) * momentum_score

    目的：避免“只看历史有效性”导致错过当下强势主线，也避免“只看动量”导致选到信号不适配的指数。
    """
    if int(topk) <= 0:
        return {}
    uni = [str(c) for c in universe]
    min_needed = min(int(topk), 4)
    w_eff = float(np.clip(float(w_eff), 0.0, 1.0))

    eff_weights = {
        "str_mean": float(eff_w_mean),
        "str_tstat": float(eff_w_tstat),
        "str_win": float(eff_w_win),
        "str_n": float(eff_w_n),
    }
    mom_weights = {
        "mom120": float(mom_w_120),
        "mom20": float(mom_w_20),
        "poshold": float(mom_w_poshold),
    }

    def _norm_w(w: Dict[str, float]) -> Dict[str, float]:
        tot = float(sum(max(0.0, v) for v in w.values()))
        if tot <= 0:
            return {k: 0.0 for k in w}
        return {k: max(0.0, float(v)) / tot for k, v in w.items()}

    eff_weights = _norm_w(eff_weights)
    mom_weights = _norm_w(mom_weights)

    def _has_fresh_data(code: str, asof: pd.Timestamp) -> bool:
        df = indicators.get(str(code))
        if df is None or df.empty:
            return False
        d = last_available(df, asof)
        if d is None:
            return False
        if int(max_stale_days) > 0:
            gap = int((pd.to_datetime(asof) - pd.to_datetime(d)).days)
            if gap > int(max_stale_days):
                return False
        if int(min_close_obs) > 0:
            if "close" not in df.columns:
                return False
            close = pd.to_numeric(df.loc[:d, "close"], errors="coerce").dropna()
            if int(len(close)) < int(min_close_obs):
                return False
        return True

    thr_n = float(math.log1p(int(min_trades))) if int(min_trades) > 0 else 0.0

    out: Dict[pd.Timestamp, set[str]] = {}
    for asof, ranked in ranked_by_rebalance.items():
        asof_ts = pd.to_datetime(asof)
        r = ranked.reindex(uni).copy()
        # 必要列（缺失则用NaN，后续按coverage衰减）
        for col in set(list(eff_weights.keys()) + list(mom_weights.keys())):
            if col not in r.columns:
                r[col] = np.nan

        # 基于交易样本数做弱门槛（避免“几乎没交易”）
        eligible = pd.Series(True, index=r.index)
        if thr_n > 0 and "str_n" in r.columns:
            eligible = eligible & (pd.to_numeric(r["str_n"], errors="coerce") >= thr_n)

        # 计算每个 code 的 eff_score / mom_score（NaN 特征按0处理，同时按覆盖率做衰减）
        eff_score = pd.Series(0.0, index=r.index, dtype=float)
        eff_den = pd.Series(0.0, index=r.index, dtype=float)
        for f, w in eff_weights.items():
            if w <= 0:
                continue
            v = pd.to_numeric(r[f], errors="coerce")
            m = v.notna()
            eff_score.loc[m] += float(w) * v.loc[m].astype(float)
            eff_den.loc[m] += float(w)
        eff = pd.Series(np.nan, index=r.index, dtype=float)
        m_eff = eff_den > 0
        eff.loc[m_eff] = (eff_score.loc[m_eff] / eff_den.loc[m_eff]).astype(float)

        mom_score = pd.Series(0.0, index=r.index, dtype=float)
        mom_den = pd.Series(0.0, index=r.index, dtype=float)
        for f, w in mom_weights.items():
            if w <= 0:
                continue
            v = pd.to_numeric(r[f], errors="coerce")
            m = v.notna()
            mom_score.loc[m] += float(w) * v.loc[m].astype(float)
            mom_den.loc[m] += float(w)
        mom = pd.Series(np.nan, index=r.index, dtype=float)
        m_mom = mom_den > 0
        mom.loc[m_mom] = (mom_score.loc[m_mom] / mom_den.loc[m_mom]).astype(float)

        # hybrid: 需要同时有一定覆盖（任一侧完全缺失则会变NaN）
        hybrid = w_eff * eff + (1.0 - w_eff) * mom
        df_score = pd.DataFrame({"hybrid": hybrid, "eff": eff, "mom": mom, "eligible": eligible})
        df_score = df_score[df_score["eligible"]].dropna(subset=["hybrid"]).sort_values("hybrid", ascending=False)

        chosen: List[str] = []
        for code in df_score.index.astype(str).tolist():
            if not _has_fresh_data(code, asof_ts):
                continue
            chosen.append(code)
            if len(chosen) >= int(topk):
                break

        # fallback: 放宽 min_trades（只为填满 topk）
        if len(chosen) < min_needed and int(min_trades) > 0:
            df_score2 = pd.DataFrame({"hybrid": hybrid}).dropna().sort_values("hybrid", ascending=False)
            chosen2: List[str] = []
            for code in df_score2.index.astype(str).tolist():
                if not _has_fresh_data(code, asof_ts):
                    continue
                chosen2.append(code)
                if len(chosen2) >= int(topk):
                    break
            chosen = chosen2

        out[asof_ts] = set(chosen)

    return out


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


def _clear_open_state(slot: Slot) -> None:
    slot.open_sell = None
    slot.open_sell_idx = None
    slot.open_buy_idx = None
    slot.open_factor = None
    slot.open_entry_price = None
    slot.open_entry_value = None


def simulate_baseline_all_mtm(
    trades: List[Trade],
    trading_dates: List[pd.Timestamp],
    universe: List[str],
    close_matrix: Dict[str, np.ndarray],
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
    date_to_idx: Dict[pd.Timestamp, int],
) -> Tuple[pd.DataFrame, Dict[str, float], int]:
    n = len(universe)
    slots = [Slot(code=code, value=1.0 / n) for code in universe]

    equity_vals: List[float] = []
    executed = 0

    for d in trading_dates:
        t_idx = date_to_idx[pd.to_datetime(d)]

        # MTM update + close
        for slot in slots:
            if slot.open_sell_idx is None:
                continue
            code = str(slot.code)
            if t_idx < int(slot.open_sell_idx):
                px = float(close_matrix[code][t_idx])
                if np.isfinite(px) and slot.open_entry_price and slot.open_entry_value:
                    slot.value = float(slot.open_entry_value) * px / float(slot.open_entry_price)
            elif t_idx == int(slot.open_sell_idx):
                if slot.open_entry_value is not None and slot.open_factor is not None:
                    slot.value = float(slot.open_entry_value) * float(slot.open_factor)
                _clear_open_state(slot)

        # open
        for slot in slots:
            if slot.code is None or slot.open_sell_idx is not None:
                continue
            key = (str(slot.code), int(t_idx))
            tinfo = trade_lookup_idx.get(key)
            if tinfo is None:
                continue
            sell_idx, factor = tinfo
            px0 = float(close_matrix[str(slot.code)][t_idx])
            if not np.isfinite(px0) or px0 <= 0:
                continue
            slot.open_sell_idx = int(sell_idx)
            slot.open_buy_idx = int(t_idx)
            slot.open_factor = float(factor)
            slot.open_entry_price = float(px0)
            slot.open_entry_value = float(slot.value)
            executed += 1

        equity_vals.append(float(sum(s.value for s in slots)))

    equity = pd.Series(equity_vals, index=pd.to_datetime(trading_dates), name="equity").sort_index()
    metrics = compute_mtm_metrics(equity)
    equity_curve = equity.reset_index().rename(columns={"index": "date"})
    return equity_curve, metrics, executed


def simulate_periodic_pool(
    trades: List[Trade],
    indicators: Dict[str, pd.DataFrame],
    trading_dates: List[pd.Timestamp],
    rebalance_dates: List[pd.Timestamp],
    universe: List[str],
    pool_size: int,
    weights: Dict[str, float],
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    trade_lookup: Optional[Dict[Tuple[str, pd.Timestamp], Trade]] = None,
    ranked_by_rebalance: Optional[Dict[pd.Timestamp, pd.DataFrame]] = None,
    corr_by_rebalance: Optional[Dict[pd.Timestamp, Optional[pd.DataFrame]]] = None,
    eligible_by_rebalance: Optional[Dict[pd.Timestamp, set[str]]] = None,
    core_codes: Optional[List[str]] = None,
    core_slots: int = 0,
    corr_skip_core: bool = True,
    rebalance_map: Optional[Dict[pd.Timestamp, pd.Timestamp]] = None,
    score_keep_delta: float = 0.0,
    weights_by_rebalance: Optional[Dict[pd.Timestamp, Dict[str, float]]] = None,
    buffer_by_rebalance: Optional[Dict[pd.Timestamp, int]] = None,
    score_keep_delta_by_rebalance: Optional[Dict[pd.Timestamp, float]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, float, float, float, int, float, pd.Series]:
    trade_lookup = trade_lookup or build_trade_lookup(trades)

    core_codes = [str(c) for c in (core_codes or []) if str(c)]
    if core_slots < 0 or core_slots > pool_size:
        raise ValueError("core_slots 必须满足 0 <= core_slots <= pool_size")
    core_fixed = core_codes[: int(core_slots)] if int(core_slots) > 0 else []
    if core_fixed and len(core_fixed) != len(set(core_fixed)):
        raise ValueError("core_codes 存在重复代码，请去重后再试。")
    if core_codes and core_slots and len(core_fixed) != int(core_slots):
        raise ValueError("core_slots > 0 时，请确保 core_codes 的数量 >= core_slots。")

    slots: List[Slot] = []
    for i in range(pool_size):
        is_core = i < int(core_slots)
        code = core_fixed[i] if i < len(core_fixed) else None
        slots.append(Slot(code=code, value=1.0 / pool_size, is_core=is_core))

    selection_rows = []
    equity_points = []
    turnover_list: List[float] = []
    last_selected: List[str] = []
    executed = 0
    executed_buys: List[pd.Timestamp] = []

    if rebalance_map is None:
        rebalance_map_ts: Dict[pd.Timestamp, pd.Timestamp] = {pd.to_datetime(d): pd.to_datetime(d) for d in rebalance_dates}
    else:
        rebalance_map_ts = {pd.to_datetime(k): pd.to_datetime(v) for k, v in rebalance_map.items()}
    rebalance_set = set(rebalance_map_ts.keys())

    for d in trading_dates:
        # close
        for slot in slots:
            if slot.is_open and slot.open_sell == d:
                slot.value *= float(slot.open_factor)
                slot.open_sell = None
                slot.open_factor = None

        # rebalance: 只替换空闲槽位（有持仓的锁定）
        if d in rebalance_set:
            asof = rebalance_map_ts[pd.to_datetime(d)]
            dynamic_core = (int(core_slots) > 0) and (not core_fixed)
            eligible_set = (
                eligible_by_rebalance.get(pd.to_datetime(asof))
                if (eligible_by_rebalance is not None and eligible_by_rebalance)
                else None
            )

            weights_cur = weights_by_rebalance.get(asof, weights) if weights_by_rebalance is not None else weights
            buffer_cur = int(buffer_by_rebalance.get(asof, buffer)) if buffer_by_rebalance is not None else int(buffer)
            score_keep_delta_cur = (
                float(score_keep_delta_by_rebalance.get(asof, score_keep_delta))
                if score_keep_delta_by_rebalance is not None
                else float(score_keep_delta)
            )

            if corr_by_rebalance is not None and asof in corr_by_rebalance:
                corr = corr_by_rebalance[asof]
            else:
                corr = compute_corr_matrix(indicators, asof, lookback=corr_lookback, codes=universe)

            if ranked_by_rebalance is not None and asof in ranked_by_rebalance:
                ranked_all = ranked_by_rebalance[asof].reindex(universe)
            else:
                snap = snapshot_features(indicators, asof, universe, features=list(weights_cur.keys()))
                ranked_all = rank_cross_section(snap, FEATURE_DIRECTIONS)
            scores_all = weighted_score(ranked_all, weights_cur)

            locked_codes_open = [str(s.code) for s in slots if s.code is not None and s.is_open]

            if dynamic_core:
                core_slots_list = [s for s in slots if s.is_core]
                sat_slots_list = [s for s in slots if not s.is_core]

                core_open = list(dict.fromkeys([str(s.code) for s in core_slots_list if s.code is not None and s.is_open]))
                core_free_slots = [s for s in core_slots_list if not s.is_open]
                prev_core_free = [str(s.code) for s in core_free_slots if s.code is not None]

                eligible_core = [c for c in universe if c not in set(locked_codes_open)]
                need_core_n = max(0, int(core_slots) - len(core_open))
                eligible_core = _apply_eligibility(eligible_core, eligible_set, min_needed=need_core_n)
                scores_core = {c: float(scores_all.get(c, -1e9)) for c in eligible_core}
                core_sel = select_with_buffer(
                    scores=scores_core,
                    k=int(core_slots),
                    locked=core_open,
                    prev_free=prev_core_free,
                    corr=corr,
                    corr_threshold=corr_threshold,
                    buffer=buffer_cur,
                    score_keep_delta=float(score_keep_delta_cur),
                )
                core_sel = list(dict.fromkeys([str(c) for c in core_sel]))
                core_set = set(core_sel)

                sat_open = list(dict.fromkeys([str(s.code) for s in sat_slots_list if s.code is not None and s.is_open]))
                sat_free_slots = [s for s in sat_slots_list if not s.is_open]

                # 若某代码被选为核心，必须从卫星空闲槽位剔除（避免核心/卫星重复导致“少于4只”）
                for s in sat_free_slots:
                    if s.code is None:
                        continue
                    if str(s.code) in core_set:
                        s.code = None

                # 核心槽位更新（仅动空闲槽位）
                for s in core_free_slots:
                    if s.code is None:
                        continue
                    if str(s.code) not in core_set:
                        s.code = None
                core_assigned = [str(s.code) for s in core_slots_list if s.code is not None]
                need_core = [c for c in core_sel if c not in core_assigned]
                for code in need_core:
                    for s in core_free_slots:
                        if s.code is None:
                            s.code = code
                            break

                # 卫星选择：与核心集合严格互斥
                sat_k = int(pool_size) - int(core_slots)
                prev_sat_free = [str(s.code) for s in sat_free_slots if s.code is not None and str(s.code) not in core_set]
                sat_sel: List[str] = []
                if sat_k > 0:
                    eligible_sat = [c for c in universe if c not in core_set and c not in set(locked_codes_open)]
                    need_sat_n = max(0, int(sat_k) - len(sat_open))
                    eligible_sat = _apply_eligibility(eligible_sat, eligible_set, min_needed=need_sat_n)
                    scores_sat = {c: float(scores_all.get(c, -1e9)) for c in eligible_sat}
                    sat_sel = select_with_buffer(
                        scores=scores_sat,
                        k=sat_k,
                        locked=sat_open,
                        prev_free=prev_sat_free,
                        corr=corr,
                        corr_threshold=corr_threshold,
                        buffer=buffer_cur,
                        corr_anchor=core_sel if (not corr_skip_core and core_sel) else None,
                        score_keep_delta=float(score_keep_delta_cur),
                    )
                    sat_sel = list(dict.fromkeys([str(c) for c in sat_sel]))
                sat_set = set(sat_sel)

                for s in sat_free_slots:
                    if s.code is None:
                        continue
                    if str(s.code) not in sat_set:
                        s.code = None

                sat_assigned = [str(s.code) for s in sat_slots_list if s.code is not None]
                need_sat = [c for c in sat_sel if c not in sat_assigned]
                for code in need_sat:
                    for s in sat_free_slots:
                        if s.code is None:
                            s.code = code
                            break

                # 最终兜底：去重 + 补齐
                seen: set[str] = set()
                for s in slots:
                    if s.code is None:
                        continue
                    c = str(s.code)
                    if c in seen and (not s.is_open):
                        s.code = None
                        continue
                    seen.add(c)

                remaining = [c for c in universe if c not in seen and c not in set(locked_codes_open)]
                for s in slots:
                    if s.code is None and remaining:
                        s.code = remaining.pop(0)
                        seen.add(str(s.code))

                selected_codes = [str(s.code) for s in slots if s.code is not None]
                selected_codes = list(dict.fromkeys(selected_codes))
            else:
                # 固定核心：只替换卫星空闲槽位
                core_set = set(core_fixed)

                free_slots = [s for s in slots if not s.is_open]
                free_sat_slots = [s for s in free_slots if not s.is_core]
                prev_free = [str(s.code) for s in free_sat_slots if s.code is not None]

                locked_for_selection = list(dict.fromkeys(list(core_set) + locked_codes_open))
                eligible_codes = [c for c in universe if c not in set(locked_for_selection)]
                need_n = max(0, int(pool_size) - len(locked_for_selection))
                eligible_codes = _apply_eligibility(eligible_codes, eligible_set, min_needed=need_n)
                scores = {c: scores_all[c] for c in eligible_codes if c in scores_all}

                selection = select_with_buffer(
                    scores=scores,
                    k=pool_size,
                    locked=locked_for_selection,
                    prev_free=prev_free,
                    corr=corr,
                    corr_threshold=corr_threshold,
                    buffer=buffer_cur,
                    corr_skip=core_set if (corr_skip_core and core_set) else None,
                    score_keep_delta=float(score_keep_delta_cur),
                )

                for s in free_sat_slots:
                    if s.code is None:
                        continue
                    if str(s.code) not in selection:
                        s.code = None

                current_assigned = [str(s.code) for s in slots if s.code is not None]
                need = [c for c in selection if c not in current_assigned]
                for code in need:
                    for s in free_sat_slots:
                        if s.code is None:
                            s.code = code
                            break

                remaining = [c for c in universe if c not in set(locked_for_selection) and c not in [str(s.code) for s in slots if s.code is not None]]
                for s in slots:
                    if s.code is None and remaining:
                        s.code = remaining.pop(0)

                selected_codes = [str(s.code) for s in slots if s.code is not None]
                selected_codes = list(dict.fromkeys(selected_codes))

            if last_selected:
                turnover = len(set(last_selected).symmetric_difference(set(selected_codes))) / 2.0
                turnover_list.append(float(turnover))
            last_selected = selected_codes

            core_now = [str(s.code) for s in slots if s.is_core and s.code is not None]
            sat_now = [str(s.code) for s in slots if (not s.is_core) and s.code is not None]
            selection_rows.append(
                {
                    "date": d,
                    "decision_date": asof,
                    "core": ",".join(core_now),
                    "satellite": ",".join(sat_now),
                    "selected": ",".join(selected_codes),
                }
            )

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
            executed_buys.append(d)

        equity_points.append((d, float(sum(s.value for s in slots))))

    equity = pd.Series([v for _, v in equity_points], index=pd.to_datetime([d for d, _ in equity_points]), name="equity")
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    days = (equity.index[-1] - equity.index[0]).days
    cagr = float((1.0 + total_return) ** (365.25 / days) - 1.0) if days > 0 else np.nan
    max_dd = float((equity / equity.cummax() - 1.0).min())
    turnover_avg = float(np.mean(turnover_list)) if turnover_list else 0.0

    equity_curve = equity.reset_index().rename(columns={"index": "date"})
    selection_df = pd.DataFrame(selection_rows)
    buy_year = pd.Series(pd.to_datetime(executed_buys)).dt.year if executed_buys else pd.Series(dtype=int)
    trades_by_year = buy_year.value_counts().sort_index()

    return equity_curve, selection_df, total_return, cagr, max_dd, executed, turnover_avg, trades_by_year


def simulate_periodic_pool_mtm(
    trades: List[Trade],
    indicators: Dict[str, pd.DataFrame],
    trading_dates: List[pd.Timestamp],
    rebalance_dates: List[pd.Timestamp],
    universe: List[str],
    pool_size: int,
    weights: Dict[str, float],
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    close_matrix: Dict[str, np.ndarray],
    trade_lookup_idx: Dict[Tuple[str, int], Tuple[int, float]],
    date_to_idx: Dict[pd.Timestamp, int],
    scores_by_rebalance: Optional[Dict[pd.Timestamp, Dict[str, float]]] = None,
    ranked_by_rebalance: Optional[Dict[pd.Timestamp, pd.DataFrame]] = None,
    corr_by_rebalance: Optional[Dict[pd.Timestamp, Optional[pd.DataFrame]]] = None,
    eligible_by_rebalance: Optional[Dict[pd.Timestamp, set[str]]] = None,
    core_codes: Optional[List[str]] = None,
    core_slots: int = 0,
    corr_skip_core: bool = True,
    rebalance_map: Optional[Dict[pd.Timestamp, pd.Timestamp]] = None,
    score_keep_delta: float = 0.0,
    min_hold_rebalances: int = 0,
    weights_by_rebalance: Optional[Dict[pd.Timestamp, Dict[str, float]]] = None,
    buffer_by_rebalance: Optional[Dict[pd.Timestamp, int]] = None,
    score_keep_delta_by_rebalance: Optional[Dict[pd.Timestamp, float]] = None,
    min_hold_rebalances_by_rebalance: Optional[Dict[pd.Timestamp, int]] = None,
    core_slots_by_rebalance: Optional[Dict[pd.Timestamp, int]] = None,
    corr_threshold_by_rebalance: Optional[Dict[pd.Timestamp, float]] = None,
    score_adjust_by_rebalance: Optional[Dict[pd.Timestamp, Dict[str, float]]] = None,
    keep_bonus: float = 0.0,
    keep_bonus_core: Optional[float] = None,
    keep_bonus_sat: Optional[float] = None,
    buffer_core: Optional[int] = None,
    buffer_sat: Optional[int] = None,
    score_keep_delta_core: Optional[float] = None,
    score_keep_delta_sat: Optional[float] = None,
    min_hold_rebalances_core: Optional[int] = None,
    min_hold_rebalances_sat: Optional[int] = None,
    cash_annual_rate: float = 0.0,
    on_day: Optional[Callable[[pd.Timestamp, List[Slot], float], None]] = None,
    on_trade_open: Optional[Callable[[dict], None]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float], int, float, pd.Series]:
    core_codes = [str(c) for c in (core_codes or []) if str(c)]
    if core_slots < 0 or core_slots > pool_size:
        raise ValueError("core_slots 必须满足 0 <= core_slots <= pool_size")
    core_fixed = core_codes[: int(core_slots)] if int(core_slots) > 0 else []
    if core_codes and core_slots and len(core_fixed) != int(core_slots):
        raise ValueError("core_slots > 0 时，请确保 core_codes 的数量 >= core_slots。")
    if core_fixed and core_slots_by_rebalance is not None:
        raise ValueError("不支持固定核心(core_codes) + 动态 core_slots_by_rebalance（请改为动态核心或去掉动态映射）")

    slots: List[Slot] = []
    for i in range(pool_size):
        is_core = i < int(core_slots)
        code = core_fixed[i] if i < len(core_fixed) else None
        slots.append(Slot(code=code, value=1.0 / pool_size, is_core=is_core))

    if rebalance_map is None:
        rebalance_map_ts: Dict[pd.Timestamp, pd.Timestamp] = {pd.to_datetime(d): pd.to_datetime(d) for d in rebalance_dates}
    else:
        rebalance_map_ts = {pd.to_datetime(k): pd.to_datetime(v) for k, v in rebalance_map.items()}
    rebalance_set = set(rebalance_map_ts.keys())

    min_hold_map_ts: Optional[Dict[pd.Timestamp, int]] = None
    if min_hold_rebalances_by_rebalance is not None:
        min_hold_map_ts = {pd.to_datetime(k): int(v) for k, v in min_hold_rebalances_by_rebalance.items()}

    core_slots_map_ts: Optional[Dict[pd.Timestamp, int]] = None
    if core_slots_by_rebalance is not None:
        core_slots_map_ts = {pd.to_datetime(k): int(v) for k, v in core_slots_by_rebalance.items()}

    corr_threshold_map_ts: Optional[Dict[pd.Timestamp, float]] = None
    if corr_threshold_by_rebalance is not None:
        corr_threshold_map_ts = {pd.to_datetime(k): float(v) for k, v in corr_threshold_by_rebalance.items()}

    score_adjust_map_ts: Optional[Dict[pd.Timestamp, Dict[str, float]]] = None
    if score_adjust_by_rebalance is not None:
        score_adjust_map_ts = {}
        for k, v in score_adjust_by_rebalance.items():
            if not isinstance(v, dict) or not v:
                continue
            adj = {str(code): float(delta) for code, delta in v.items() if str(code).strip() and np.isfinite(float(delta))}
            if adj:
                score_adjust_map_ts[pd.to_datetime(k)] = adj

    selection_rows = []
    turnover_list: List[float] = []
    last_selected: List[str] = []
    executed_buys: List[pd.Timestamp] = []

    equity_vals: List[float] = []

    cash_rate = float(cash_annual_rate) if np.isfinite(float(cash_annual_rate)) else 0.0
    prev_date: Optional[pd.Timestamp] = None

    for d in trading_dates:
        t_idx = date_to_idx[pd.to_datetime(d)]

        # cash interest accrual on idle slots (自然日年化；跨周末/节假日按日历天数计息)
        if cash_rate > 0 and prev_date is not None:
            gap_days = int((pd.to_datetime(d) - pd.to_datetime(prev_date)).days)
            if gap_days > 0:
                rf = float((1.0 + cash_rate) ** (float(gap_days) / 365.25))
                if np.isfinite(rf) and rf > 0:
                    for slot in slots:
                        if slot.open_sell_idx is None:
                            slot.value = float(slot.value) * rf

        # MTM update + close
        for slot in slots:
            if slot.open_sell_idx is None:
                continue
            code = str(slot.code)
            if t_idx < int(slot.open_sell_idx):
                px = float(close_matrix[code][t_idx])
                if np.isfinite(px) and slot.open_entry_price and slot.open_entry_value:
                    slot.value = float(slot.open_entry_value) * px / float(slot.open_entry_price)
            elif t_idx == int(slot.open_sell_idx):
                if slot.open_entry_value is not None and slot.open_factor is not None:
                    slot.value = float(slot.open_entry_value) * float(slot.open_factor)
                _clear_open_state(slot)

        # rebalance
        if pd.to_datetime(d) in rebalance_set:
            prev_codes = [s.code for s in slots]
            asof = rebalance_map_ts[pd.to_datetime(d)]
            core_slots_cur = int(core_slots_map_ts.get(asof, core_slots)) if core_slots_map_ts is not None else int(core_slots)
            if core_slots_cur < 0 or core_slots_cur > int(pool_size):
                raise ValueError(f"core_slots_by_rebalance[{asof.date()}]={core_slots_cur} 超出范围 0..{pool_size}")

            corr_threshold_cur = (
                float(corr_threshold_map_ts.get(asof, corr_threshold))
                if corr_threshold_map_ts is not None
                else float(corr_threshold)
            )

            # dynamic core slots: always use fixed slot order (front=core)
            for i, slot in enumerate(slots):
                slot.is_core = bool(i < int(core_slots_cur))

            dynamic_core = (int(core_slots_cur) > 0) and (not core_fixed)
            eligible_set = (
                eligible_by_rebalance.get(pd.to_datetime(asof))
                if (eligible_by_rebalance is not None and eligible_by_rebalance)
                else None
            )

            weights_cur = weights_by_rebalance.get(asof, weights) if weights_by_rebalance is not None else weights
            buffer_cur = int(buffer_by_rebalance.get(asof, buffer)) if buffer_by_rebalance is not None else int(buffer)
            score_keep_delta_cur = (
                float(score_keep_delta_by_rebalance.get(asof, score_keep_delta))
                if score_keep_delta_by_rebalance is not None
                else float(score_keep_delta)
            )
            keep_bonus_cur = float(keep_bonus) if np.isfinite(float(keep_bonus)) else 0.0

            buffer_core_cur = int(buffer_core) if buffer_core is not None else int(buffer_cur)
            buffer_sat_cur = int(buffer_sat) if buffer_sat is not None else int(buffer_cur)
            buffer_core_cur = int(max(0, buffer_core_cur))
            buffer_sat_cur = int(max(0, buffer_sat_cur))

            score_keep_delta_core_cur = (
                float(score_keep_delta_core) if score_keep_delta_core is not None else float(score_keep_delta_cur)
            )
            score_keep_delta_sat_cur = (
                float(score_keep_delta_sat) if score_keep_delta_sat is not None else float(score_keep_delta_cur)
            )
            if not np.isfinite(float(score_keep_delta_core_cur)):
                score_keep_delta_core_cur = 0.0
            if not np.isfinite(float(score_keep_delta_sat_cur)):
                score_keep_delta_sat_cur = 0.0

            keep_bonus_core_cur = float(keep_bonus_core) if keep_bonus_core is not None else float(keep_bonus_cur)
            keep_bonus_sat_cur = float(keep_bonus_sat) if keep_bonus_sat is not None else float(keep_bonus_cur)
            if not np.isfinite(float(keep_bonus_core_cur)):
                keep_bonus_core_cur = 0.0
            if not np.isfinite(float(keep_bonus_sat_cur)):
                keep_bonus_sat_cur = 0.0

            if corr_by_rebalance is not None and asof in corr_by_rebalance:
                corr = corr_by_rebalance[asof]
            else:
                corr = compute_corr_matrix(indicators, asof, lookback=corr_lookback, codes=universe)

            if ranked_by_rebalance is not None and asof in ranked_by_rebalance:
                ranked_all = ranked_by_rebalance[asof].reindex(universe)
            else:
                snap = snapshot_features(indicators, asof, universe, features=list(weights_cur.keys()))
                ranked_all = rank_cross_section(snap, FEATURE_DIRECTIONS)
            if scores_by_rebalance is not None and asof in scores_by_rebalance:
                scores_all = {
                    str(code): float(v)
                    for code, v in (scores_by_rebalance.get(asof) or {}).items()
                    if str(code).strip() and np.isfinite(float(v))
                }
            else:
                scores_all = weighted_score(ranked_all, weights_cur)
            if score_adjust_map_ts is not None:
                adj = score_adjust_map_ts.get(pd.to_datetime(asof))
                if adj:
                    for code, delta in adj.items():
                        if code in scores_all:
                            scores_all[code] = float(scores_all[code]) + float(delta)

            locked_codes_open = [str(s.code) for s in slots if s.code is not None and s.open_sell_idx is not None]
            if min_hold_map_ts is not None:
                min_hold_cur = int(max(0, int(min_hold_map_ts.get(pd.to_datetime(asof), int(min_hold_rebalances)))))
            else:
                min_hold_cur = int(max(0, int(min_hold_rebalances)))

            min_hold_core_cur = int(min_hold_rebalances_core) if min_hold_rebalances_core is not None else int(min_hold_cur)
            min_hold_sat_cur = int(min_hold_rebalances_sat) if min_hold_rebalances_sat is not None else int(min_hold_cur)
            min_hold_core_cur = int(max(0, min_hold_core_cur))
            min_hold_sat_cur = int(max(0, min_hold_sat_cur))

            if dynamic_core:
                core_slots_list = [s for s in slots if s.is_core]
                sat_slots_list = [s for s in slots if not s.is_core]

                core_open = list(
                    dict.fromkeys([str(s.code) for s in core_slots_list if s.code is not None and s.open_sell_idx is not None])
                )
                core_free_slots = [s for s in core_slots_list if s.open_sell_idx is None]
                core_hold_locked = (
                    [
                        str(s.code)
                        for s in core_free_slots
                        if s.code is not None and int(s.hold_rebalances) < int(min_hold_core_cur)
                    ]
                    if int(min_hold_core_cur) > 0
                    else []
                )
                core_locked = list(dict.fromkeys(core_open + core_hold_locked))
                prev_core_free = [str(s.code) for s in core_free_slots if s.code is not None]

                eligible_core = [c for c in universe if c not in set(locked_codes_open)]
                need_core_n = max(0, int(core_slots_cur) - len(core_locked))
                eligible_core = _apply_eligibility(eligible_core, eligible_set, min_needed=need_core_n)
                scores_core = {c: float(scores_all.get(c, -1e9)) for c in eligible_core}
                core_sel = select_with_buffer(
                    scores=scores_core,
                    k=int(core_slots_cur),
                    locked=core_locked,
                    prev_free=prev_core_free,
                    corr=corr,
                    corr_threshold=float(corr_threshold_cur),
                    buffer=int(buffer_core_cur),
                    score_keep_delta=float(score_keep_delta_core_cur),
                    keep_bonus=float(keep_bonus_core_cur),
                )
                core_sel = list(dict.fromkeys([str(c) for c in core_sel]))
                core_set = set(core_sel)

                sat_open = list(
                    dict.fromkeys([str(s.code) for s in sat_slots_list if s.code is not None and s.open_sell_idx is not None])
                )
                sat_free_slots = [s for s in sat_slots_list if s.open_sell_idx is None]

                for s in sat_free_slots:
                    if s.code is None:
                        continue
                    if str(s.code) in core_set:
                        s.code = None

                sat_hold_locked = (
                    [
                        str(s.code)
                        for s in sat_free_slots
                        if s.code is not None
                        and int(s.hold_rebalances) < int(min_hold_sat_cur)
                        and str(s.code) not in core_set
                    ]
                    if int(min_hold_sat_cur) > 0
                    else []
                )
                sat_locked = list(dict.fromkeys(sat_open + sat_hold_locked))

                for s in core_free_slots:
                    if s.code is None:
                        continue
                    if str(s.code) not in core_set:
                        s.code = None
                core_assigned = [str(s.code) for s in core_slots_list if s.code is not None]
                need_core = [c for c in core_sel if c not in core_assigned]
                for code in need_core:
                    for s in core_free_slots:
                        if s.code is None:
                            s.code = code
                            break

                sat_k = int(pool_size) - int(core_slots_cur)
                prev_sat_free = [str(s.code) for s in sat_free_slots if s.code is not None and str(s.code) not in core_set]
                sat_sel: List[str] = []
                if sat_k > 0:
                    eligible_sat = [c for c in universe if c not in core_set and c not in set(locked_codes_open)]
                    need_sat_n = max(0, int(sat_k) - len(sat_locked))
                    eligible_sat = _apply_eligibility(eligible_sat, eligible_set, min_needed=need_sat_n)
                    scores_sat = {c: float(scores_all.get(c, -1e9)) for c in eligible_sat}
                    sat_sel = select_with_buffer(
                        scores=scores_sat,
                        k=sat_k,
                        locked=sat_locked,
                        prev_free=prev_sat_free,
                        corr=corr,
                        corr_threshold=float(corr_threshold_cur),
                        buffer=int(buffer_sat_cur),
                        corr_anchor=core_sel if (not corr_skip_core and core_sel) else None,
                        score_keep_delta=float(score_keep_delta_sat_cur),
                        keep_bonus=float(keep_bonus_sat_cur),
                    )
                    sat_sel = list(dict.fromkeys([str(c) for c in sat_sel]))
                sat_set = set(sat_sel)

                for s in sat_free_slots:
                    if s.code is None:
                        continue
                    if str(s.code) not in sat_set:
                        s.code = None

                sat_assigned = [str(s.code) for s in sat_slots_list if s.code is not None]
                need_sat = [c for c in sat_sel if c not in sat_assigned]
                for code in need_sat:
                    for s in sat_free_slots:
                        if s.code is None:
                            s.code = code
                            break

                seen: set[str] = set()
                for s in slots:
                    if s.code is None:
                        continue
                    c = str(s.code)
                    if c in seen and (s.open_sell_idx is None):
                        s.code = None
                        continue
                    seen.add(c)

                remaining = [c for c in universe if c not in seen and c not in set(locked_codes_open)]
                for s in slots:
                    if s.code is None and remaining:
                        s.code = remaining.pop(0)
                        seen.add(str(s.code))

                selected_codes = [str(s.code) for s in slots if s.code is not None]
                selected_codes = list(dict.fromkeys(selected_codes))
            else:
                core_set = set(core_fixed)
                free_slots = [s for s in slots if s.open_sell_idx is None]
                free_sat_slots = [s for s in free_slots if not s.is_core]
                prev_free = [str(s.code) for s in free_sat_slots if s.code is not None]

                hold_locked = (
                    [
                        str(s.code)
                        for s in free_sat_slots
                        if s.code is not None and int(s.hold_rebalances) < int(min_hold_sat_cur)
                    ]
                    if int(min_hold_sat_cur) > 0
                    else []
                )
                locked_for_selection = list(dict.fromkeys(list(core_set) + locked_codes_open + hold_locked))
                eligible_codes = [c for c in universe if c not in set(locked_for_selection)]
                need_n = max(0, int(pool_size) - len(locked_for_selection))
                eligible_codes = _apply_eligibility(eligible_codes, eligible_set, min_needed=need_n)
                scores = {c: scores_all[c] for c in eligible_codes if c in scores_all}

                selection = select_with_buffer(
                    scores=scores,
                    k=pool_size,
                    locked=locked_for_selection,
                    prev_free=prev_free,
                    corr=corr,
                    corr_threshold=float(corr_threshold_cur),
                    buffer=int(buffer_sat_cur),
                    corr_skip=core_set if (corr_skip_core and core_set) else None,
                    score_keep_delta=float(score_keep_delta_sat_cur),
                    keep_bonus=float(keep_bonus_sat_cur),
                )

                for s in free_sat_slots:
                    if s.code is None:
                        continue
                    if str(s.code) not in selection:
                        s.code = None

                current_assigned = [str(s.code) for s in slots if s.code is not None]
                need = [c for c in selection if c not in current_assigned]
                for code in need:
                    for s in free_sat_slots:
                        if s.code is None:
                            s.code = code
                            break

                remaining = [c for c in universe if c not in set(locked_for_selection) and c not in [str(s.code) for s in slots if s.code is not None]]
                for s in slots:
                    if s.code is None and remaining:
                        s.code = remaining.pop(0)

                selected_codes = [str(s.code) for s in slots if s.code is not None]
                selected_codes = list(dict.fromkeys(selected_codes))

            # update min-hold counters (per-slot)
            for i, slot in enumerate(slots):
                prev_code = prev_codes[i] if i < len(prev_codes) else None
                new_code = slot.code
                if not new_code:
                    slot.hold_rebalances = 0
                    continue
                if prev_code != new_code:
                    slot.hold_rebalances = 0
                else:
                    slot.hold_rebalances = int(slot.hold_rebalances) + 1

            if last_selected:
                turnover = len(set(last_selected).symmetric_difference(set(selected_codes))) / 2.0
                turnover_list.append(float(turnover))
            last_selected = selected_codes

            core_now = [str(s.code) for s in slots if s.is_core and s.code is not None]
            sat_now = [str(s.code) for s in slots if (not s.is_core) and s.code is not None]
            selection_rows.append(
                {
                    "date": d,
                    "decision_date": asof,
                    "core": ",".join(core_now),
                    "satellite": ",".join(sat_now),
                    "selected": ",".join(selected_codes),
                }
            )

        # open trades for flat slots
        for slot_idx, slot in enumerate(slots):
            if slot.code is None or slot.open_sell_idx is not None:
                continue
            key = (str(slot.code), int(t_idx))
            tinfo = trade_lookup_idx.get(key)
            if tinfo is None:
                continue
            sell_idx, factor = tinfo
            px0 = float(close_matrix[str(slot.code)][t_idx])
            if not np.isfinite(px0) or px0 <= 0:
                continue
            slot.open_sell_idx = int(sell_idx)
            slot.open_buy_idx = int(t_idx)
            slot.open_factor = float(factor)
            slot.open_entry_price = float(px0)
            slot.open_entry_value = float(slot.value)
            executed_buys.append(pd.to_datetime(d))
            if on_trade_open is not None:
                try:
                    sell_date = pd.to_datetime(trading_dates[int(sell_idx)]) if int(sell_idx) < len(trading_dates) else None
                    on_trade_open(
                        {
                            "code": str(slot.code),
                            "slot": int(slot_idx),
                            "buy_date": pd.to_datetime(d),
                            "sell_date": sell_date,
                            "buy_idx": int(t_idx),
                            "sell_idx": int(sell_idx),
                            "factor": float(factor),
                            "entry_price": float(px0),
                            "entry_value": float(slot.open_entry_value) if slot.open_entry_value is not None else float(slot.value),
                            "is_core": bool(slot.is_core),
                        }
                    )
                except Exception:
                    # 避免回测核心因 UI/导出回调异常而中断
                    pass

        equity_today = float(sum(s.value for s in slots))
        equity_vals.append(equity_today)
        if on_day is not None:
            try:
                on_day(pd.to_datetime(d), slots, float(equity_today))
            except Exception:
                pass
        prev_date = pd.to_datetime(d)

    equity = pd.Series(equity_vals, index=pd.to_datetime(trading_dates), name="equity").sort_index()
    metrics = compute_mtm_metrics(equity)
    equity_curve = equity.reset_index().rename(columns={"index": "date"})
    selection_df = pd.DataFrame(selection_rows)

    buy_year = pd.Series(pd.to_datetime(executed_buys)).dt.year if executed_buys else pd.Series(dtype=int)
    trades_by_year = buy_year.value_counts().sort_index()
    turnover_avg = float(np.mean(turnover_list)) if turnover_list else 0.0
    executed = int(len(executed_buys))

    return equity_curve, selection_df, metrics, executed, turnover_avg, trades_by_year


def compute_subperiod_cagr(equity_curve: pd.DataFrame, start_year: int, end_year: int) -> float:
    if equity_curve.empty:
        return np.nan
    s = equity_curve.copy()
    s["date"] = pd.to_datetime(s["date"])
    s = s.set_index("date")["equity"].sort_index()
    start = pd.Timestamp(f"{start_year}-01-01")
    end = pd.Timestamp(f"{end_year}-12-31")
    s = s.loc[(s.index >= start) & (s.index <= end)]
    if len(s) < 2:
        return np.nan
    total = float(s.iloc[-1] / s.iloc[0] - 1.0)
    days = (s.index[-1] - s.index[0]).days
    return float((1.0 + total) ** (365.25 / days) - 1.0) if days > 0 else np.nan


def pareto_front_2d(
    df: pd.DataFrame,
    x: str,
    y: str,
    maximize_x: bool,
    maximize_y: bool,
) -> pd.DataFrame:
    """
    2D Pareto front（非支配集合）。

    约定：maximize 表示越大越好；否则越小越好。
    仅保留 y 方向“严格改进”的点（避免同一前沿上的重复点）。
    """
    if df.empty or x not in df.columns or y not in df.columns:
        return pd.DataFrame()
    d = df.copy()
    d = d[np.isfinite(d[x]) & np.isfinite(d[y])].copy()
    if d.empty:
        return d

    d = d.sort_values([x, y], ascending=[not maximize_x, not maximize_y]).reset_index(drop=True)
    keep_idx: List[int] = []
    best_y: Optional[float] = None
    for i, row in d.iterrows():
        yv = float(row[y])
        if best_y is None:
            keep_idx.append(i)
            best_y = yv
            continue
        if maximize_y:
            if yv > float(best_y):
                keep_idx.append(i)
                best_y = yv
        else:
            if yv < float(best_y):
                keep_idx.append(i)
                best_y = yv
    return d.loc[keep_idx].reset_index(drop=True)


def add_multiobjective_scores(
    df: pd.DataFrame,
    objectives: Dict[str, bool],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    为多目标（CAGR/回撤/修复/频率/换手等）生成归一化指标与综合分。

    objectives: {col: maximize?}
    输出列：
    - norm_{col}: 归一化到[0,1]（越大越好）
    - mo_mean:   各目标平均分
    - mo_min:    各目标最小分（maximin，更偏“均衡不短板”）
    - mo_l2:     到理想点(1,...,1)的负L2距离（越大越好）
    """
    if df.empty:
        return df.copy(), []
    out = df.copy()
    norm_cols: List[str] = []
    for col, maximize in objectives.items():
        if col not in out.columns:
            continue
        v = pd.to_numeric(out[col], errors="coerce").astype(float)
        if v.notna().any():
            vmin = float(v.min(skipna=True))
            vmax = float(v.max(skipna=True))
        else:
            vmin = np.nan
            vmax = np.nan
        name = f"norm_{col}"
        if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-12:
            out[name] = 0.5
        else:
            if maximize:
                out[name] = (v - vmin) / (vmax - vmin)
            else:
                out[name] = (vmax - v) / (vmax - vmin)
        norm_cols.append(name)

    if norm_cols:
        out["mo_mean"] = out[norm_cols].mean(axis=1)
        out["mo_min"] = out[norm_cols].min(axis=1)
        out["mo_l2"] = -np.sqrt(((1.0 - out[norm_cols]) ** 2).sum(axis=1))
    else:
        out["mo_mean"] = np.nan
        out["mo_min"] = np.nan
        out["mo_l2"] = np.nan
    return out, norm_cols


def dirichlet_weights(rng: np.random.Generator, features: List[str], alpha: float) -> Dict[str, float]:
    w = rng.dirichlet([alpha] * len(features))
    return {f: float(wi) for f, wi in zip(features, w)}


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(0.0, float(v)) for v in weights.values())
    if total <= 0:
        return {k: 0.0 for k in weights}
    return {k: float(v) / total for k, v in weights.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", default="交易明细_20260103_211114.xlsx", help="交易明细xlsx")
    parser.add_argument("--processed-dir", default="指数策略/processed_data", help="processed_data目录")
    parser.add_argument("--universe", default="", help="直接指定候选池（逗号分隔），优先级高于--universe-xlsx/默认池")
    parser.add_argument("--universe-xlsx", default="", help="从“指数有效性分类”Excel加载候选池（为空则使用默认14池）")
    parser.add_argument("--universe-sheet", default=DEFAULT_CLASSIFICATION_SHEET, help="universe-xlsx 的sheet名（默认：全部指数）")
    parser.add_argument("--universe-expect-min", type=float, default=0.7, help="universe-xlsx筛选：期望值(%%)下限")
    parser.add_argument("--universe-sig", default="有效", help="universe-xlsx筛选：显著性分类标签（默认：有效）")
    parser.add_argument("--exclude", default="", help="从候选池排除（逗号分隔）")
    parser.add_argument("--start", default="", help="分析起始日（YYYY-MM-DD，按买入日过滤）")
    parser.add_argument("--end", default="", help="分析结束日（YYYY-MM-DD，按卖出日过滤）")
    parser.add_argument("--frequency", default="quarterly", choices=["quarterly", "monthly"], help="调仓频率")
    parser.add_argument(
        "--rebalance-timing",
        default="period_start",
        choices=["period_start", "period_end"],
        help="调仓标的决定时点：period_start=周期首日；period_end=周期末收盘决定下周期（如季度末收盘确定下季度标的）",
    )
    parser.add_argument("--pool-size", type=int, default=4, help="每周期选池数量")
    parser.add_argument("--core", default="", help="核心指数代码（逗号分隔，固定占用core-slots个槽位）")
    parser.add_argument("--core-slots", type=int, default=0, help="核心槽位数（0表示纯轮动）")
    parser.add_argument("--corr-with-core", action="store_true", help="相关性约束也限制核心（默认不限制，允许卫星与核心同向）")
    parser.add_argument("--eval", default="event", choices=["event", "mtm"], help="回测口径：event=卖出日结算；mtm=逐日盯市（用于回撤/修复）")
    parser.add_argument("--str-lookback-days", type=int, default=504, help="策略有效性因子回看天数（按卖出日滚动；0则禁用）")
    parser.add_argument("--str-shrink-k", type=float, default=10.0, help="策略均值收缩强度（越大越保守）")
    parser.add_argument("--str-min-trades", type=int, default=5, help="计算t-stat的最小样本数（小于则置0）")
    parser.add_argument("--elig-min-trades", type=int, default=0, help="弱过滤：每期入选指数需满足最近str-lookback-days内交易样本数>=N（0=不启用）")
    parser.add_argument("--smooth", type=int, default=20, help="平滑窗口（poshold/liquidity/amt_ratio/crowding）")
    parser.add_argument(
        "--poshold-source",
        default="position_opt_hold",
        choices=["position_opt_hold", "position_hold"],
        help="poshold因子来源：position_opt_hold=POSITION_OPT_HOLD；position_hold=基于POSITION阈值的持仓占比",
    )
    parser.add_argument("--position-hold-threshold", type=float, default=50.0, help="poshold-source=position_hold 时的阈值（默认50）")
    parser.add_argument("--corr-lookback", type=int, default=250, help="相关性计算回看天数")
    parser.add_argument("--corr-threshold", type=float, default=0.90, help="相关性上限（>则视为同质）")
    parser.add_argument("--buffer", type=int, default=2, help="换池缓冲：保留旧池需仍在Top(k+buffer)")
    parser.add_argument("--score-keep-delta", type=float, default=0.0, help="分差门槛：旧池跌出Top(k+buffer)但分数>=Topk边界-Δ仍可保留（Δ=0关闭）")
    parser.add_argument("--trials", type=int, default=1500, help="随机权重试验次数")
    parser.add_argument("--alpha", type=float, default=1.0, help="Dirichlet alpha（<1更稀疏，>1更均匀）")
    parser.add_argument("--seed", type=int, default=7, help="随机种子")
    parser.add_argument("--cagr-tol", type=float, default=0.0, help="不牺牲CAGR的容忍度（绝对值，如0.002=0.2%%）")
    parser.add_argument("--dd-worse", type=float, default=0.03, help="允许最大回撤比基准更差的幅度（绝对值，如0.03=3%%）")
    parser.add_argument("--max-trades", type=int, default=0, help="在可行解中额外限制交易笔数上限（0=不限制；用于在控频下优先追求CAGR）")
    parser.add_argument("--output", default="", help="输出Excel（可选）")
    args = parser.parse_args()

    exclude = [c.strip() for c in str(args.exclude).split(",") if c.strip()]
    if str(args.universe).strip():
        universe = [normalize_index_code(c) for c in str(args.universe).split(",")]
        universe = [c for c in universe if c]
    elif str(args.universe_xlsx).strip():
        universe = load_universe_from_effectiveness_xlsx(
            str(args.universe_xlsx),
            sheet=str(args.universe_sheet),
            expect_min=float(args.universe_expect_min),
            sig_label=str(args.universe_sig),
        )
    else:
        universe = list(UNIVERSE_14)
    universe = [c for c in universe if c not in set(exclude)]
    if len(universe) < args.pool_size:
        raise ValueError(f"universe({len(universe)}) < pool-size({args.pool_size})")

    core_codes = [c.strip() for c in str(args.core).split(",") if c.strip()]
    if core_codes:
        missing = [c for c in core_codes if c not in set(universe)]
        if missing:
            raise ValueError(f"core codes 不在 universe 中: {missing}")
        if int(args.core_slots) <= 0:
            args.core_slots = min(len(core_codes), int(args.pool_size))
        if int(args.core_slots) > len(core_codes):
            raise ValueError("core-slots 不能大于 core 代码数量")
        if int(args.core_slots) > int(args.pool_size):
            raise ValueError("core-slots 不能大于 pool-size")

    trades_all = load_trades(args.trades, universe=universe)
    if not trades_all:
        raise RuntimeError("未加载到任何交易记录（请检查交易明细与指数代码）")

    start_cut = pd.to_datetime(str(args.start)) if str(args.start).strip() else min(t.buy for t in trades_all)
    end_cut = pd.to_datetime(str(args.end)) if str(args.end).strip() else max(t.sell for t in trades_all)
    if start_cut > end_cut:
        raise ValueError("--start 不能晚于 --end")
    trades_all = [t for t in trades_all if t.sell <= end_cut]
    trades = [t for t in trades_all if (t.buy >= start_cut) and (t.sell <= end_cut)]
    if not trades:
        raise RuntimeError("按 --start/--end 过滤后无交易记录（注意：按买入日过滤）")

    indicators = load_indicators(args.processed_dir, universe)
    add_derived_features(
        indicators,
        smooth_window=int(args.smooth),
        poshold_source=str(args.poshold_source),
        position_hold_threshold=float(args.position_hold_threshold),
    )

    start = min(t.buy for t in trades)
    end = max(t.sell for t in trades)

    # trading calendar：取“并集”，避免部分指数起始年份不同导致交易日历截断
    all_dates = set()
    for code in universe:
        all_dates.update([d for d in indicators[code].index if start <= d <= end])
    calendar = sorted(pd.to_datetime(list(all_dates)).unique().tolist())
    if not calendar:
        raise RuntimeError("交易日历为空（请检查processed_data是否覆盖交易区间）")

    # 全量“主日历”：用于 period_end 这种“上周期末收盘决定下周期”的调仓时点
    master_dates: List[pd.Timestamp] = []
    for code in universe:
        master_dates.extend(pd.to_datetime(indicators[code].index).tolist())
    master_dates = sorted(pd.to_datetime(pd.Index(master_dates).unique()).tolist())
    if not master_dates:
        raise RuntimeError("主日历为空（请检查processed_data）")

    start_to_decision = build_period_start_to_decision(
        master_dates=master_dates,
        frequency=str(args.frequency),
        timing=str(args.rebalance_timing),
    )
    if not start_to_decision:
        raise RuntimeError("无法构造调仓周期（请检查frequency/processed_data）")

    # 回测区间内的“有效调仓日”：周期起始日；并额外在回测首日做一次初始化（用当前周期的决策日）
    sim_start = pd.to_datetime(calendar[0])
    sim_end = pd.to_datetime(calendar[-1])
    period_starts = sorted([d for d in start_to_decision.keys() if sim_start <= d <= sim_end])
    init_candidates = [d for d in start_to_decision.keys() if d <= sim_start]
    if not init_candidates:
        raise RuntimeError("找不到回测起始日前的周期起始日（请检查processed_data覆盖）")
    init_period_start = max(init_candidates)
    rebalance_map: Dict[pd.Timestamp, pd.Timestamp] = {sim_start: start_to_decision[init_period_start]}
    for d in period_starts:
        rebalance_map[pd.to_datetime(d)] = start_to_decision[pd.to_datetime(d)]

    rebalance_dates = sorted(rebalance_map.keys())
    decision_dates = sorted(pd.to_datetime(pd.Index(list(rebalance_map.values())).unique()).tolist())
    if not rebalance_dates:
        raise RuntimeError("无调仓日")

    date_to_idx = {pd.to_datetime(d): i for i, d in enumerate(calendar)}
    close_matrix = build_close_matrix(indicators, calendar, universe)
    trade_lookup_idx = build_trade_lookup_idx(trades, date_to_idx)

    if str(args.eval) == "mtm":
        base_equity, base_metrics, base_trades = simulate_baseline_all_mtm(
            trades=trades,
            trading_dates=calendar,
            universe=universe,
            close_matrix=close_matrix,
            trade_lookup_idx=trade_lookup_idx,
            date_to_idx=date_to_idx,
        )
        base_total = float(base_metrics["total_return"])
        base_cagr = float(base_metrics["cagr"])
        base_dd = float(base_metrics["max_drawdown"])
    else:
        base_equity, base_total, base_cagr, base_dd, base_trades = simulate_baseline_all(trades, calendar, universe=universe)
    base_cagr_early = compute_subperiod_cagr(base_equity, 2010, 2018)
    base_cagr_late = compute_subperiod_cagr(base_equity, 2019, 2025)
    base_cagr_2019_2021 = compute_subperiod_cagr(base_equity, 2019, 2021)
    base_cagr_2022_2025 = compute_subperiod_cagr(base_equity, 2022, 2025)
    base_cagr_min_2019_split = np.nanmin([base_cagr_2019_2021, base_cagr_2022_2025])

    print("=== 基准（全池） ===")
    print(f"Universe={len(universe)} trades={base_trades} CAGR={fmt_pct(base_cagr)} total={fmt_pct(base_total)} maxDD={fmt_pct(base_dd)}")
    if str(args.eval) == "mtm":
        bm = compute_mtm_metrics(base_equity.set_index("date")["equity"])
        print(
            f"Calmar={bm['calmar']:.2f} Ulcer={bm['ulcer_index']:.4f} "
            f"MaxTUW={bm['max_tuw_days']:.0f}d RecFromTrough={bm['recovery_days_from_trough']}"
        )
    print(f"Subperiod CAGR 2010-2018={fmt_pct(base_cagr_early)} 2019-2025={fmt_pct(base_cagr_late)}")
    print(
        f"2019-2021={fmt_pct(base_cagr_2019_2021)} 2022-2025={fmt_pct(base_cagr_2022_2025)} "
        f"min_split={fmt_pct(base_cagr_min_2019_split)}"
    )

    # 预计算：每个调仓日的横截面rank + 相关性矩阵（与权重无关，显著加速优化）
    trade_lookup = build_trade_lookup(trades)
    ranked_by_rebalance: Dict[pd.Timestamp, pd.DataFrame] = {}
    corr_by_rebalance: Dict[pd.Timestamp, Optional[pd.DataFrame]] = {}
    indicator_features = [f for f in FEATURES if not f.startswith("str_")]
    strat_feats_by_date = compute_strategy_features_by_rebalance(
        trades=trades_all,
        rebalance_dates=decision_dates,
        universe=universe,
        lookback_days=int(args.str_lookback_days),
        shrink_k=float(args.str_shrink_k),
        min_trades=int(args.str_min_trades),
    )
    eligible_by_rebalance = build_eligibility_by_rebalance(
        strat_feats_by_date=strat_feats_by_date,
        universe=universe,
        min_trades=int(args.elig_min_trades),
    )
    for d in decision_dates:
        snap_all = snapshot_features(indicators, d, universe, features=indicator_features)
        strat = strat_feats_by_date.get(pd.to_datetime(d))
        if strat is not None and not strat.empty:
            snap_all = snap_all.join(strat, how="left")
        ranked_by_rebalance[d] = rank_cross_section(snap_all, FEATURE_DIRECTIONS)
        corr_by_rebalance[d] = compute_corr_matrix(indicators, d, lookback=int(args.corr_lookback), codes=universe)

    rng = np.random.default_rng(int(args.seed))
    rows = []

    for i in range(int(args.trials)):
        w = dirichlet_weights(rng, FEATURES, alpha=float(args.alpha))
        w = normalize_weights(w)

        if str(args.eval) == "mtm":
            equity, selection, metrics, executed, turnover_avg, by_year = simulate_periodic_pool_mtm(
                trades=trades,
                indicators=indicators,
                trading_dates=calendar,
                rebalance_dates=rebalance_dates,
                rebalance_map=rebalance_map,
                universe=universe,
                pool_size=int(args.pool_size),
                weights=w,
                corr_lookback=int(args.corr_lookback),
                corr_threshold=float(args.corr_threshold),
                buffer=int(args.buffer),
                close_matrix=close_matrix,
                trade_lookup_idx=trade_lookup_idx,
                date_to_idx=date_to_idx,
                ranked_by_rebalance=ranked_by_rebalance,
                corr_by_rebalance=corr_by_rebalance,
                eligible_by_rebalance=eligible_by_rebalance,
                core_codes=core_codes,
                core_slots=int(args.core_slots),
                corr_skip_core=(not bool(args.corr_with_core)) if int(args.core_slots) > 0 else False,
                score_keep_delta=float(args.score_keep_delta),
            )
            total_return = float(metrics["total_return"])
            cagr = float(metrics["cagr"])
            max_dd = float(metrics["max_drawdown"])
        else:
            equity, selection, total_return, cagr, max_dd, executed, turnover_avg, by_year = simulate_periodic_pool(
                trades=trades,
                indicators=indicators,
                trading_dates=calendar,
                rebalance_dates=rebalance_dates,
                rebalance_map=rebalance_map,
                universe=universe,
                pool_size=int(args.pool_size),
                weights=w,
                corr_lookback=int(args.corr_lookback),
                corr_threshold=float(args.corr_threshold),
                buffer=int(args.buffer),
                trade_lookup=trade_lookup,
                ranked_by_rebalance=ranked_by_rebalance,
                corr_by_rebalance=corr_by_rebalance,
                eligible_by_rebalance=eligible_by_rebalance,
                core_codes=core_codes,
                core_slots=int(args.core_slots),
                corr_skip_core=(not bool(args.corr_with_core)) if int(args.core_slots) > 0 else False,
                score_keep_delta=float(args.score_keep_delta),
            )
            metrics = {
                "total_return": float(total_return),
                "cagr": float(cagr),
                "max_drawdown": float(max_dd),
                "calmar": np.nan,
                "ulcer_index": np.nan,
                "max_tuw_days": np.nan,
                "avg_tuw_days": np.nan,
                "recovery_days_from_trough": np.nan,
                "tuw_days_peak_to_recover": np.nan,
            }

        cagr_early = compute_subperiod_cagr(equity, 2010, 2018)
        cagr_late = compute_subperiod_cagr(equity, 2019, 2025)
        cagr_2019_2021 = compute_subperiod_cagr(equity, 2019, 2021)
        cagr_2022_2025 = compute_subperiod_cagr(equity, 2022, 2025)
        cagr_min_2019_split = np.nanmin([cagr_2019_2021, cagr_2022_2025])

        row = {
            "trial": i,
            "frequency": str(args.frequency),
            "pool_size": int(args.pool_size),
            "core": ",".join(core_codes[: int(args.core_slots)]) if core_codes else "",
            "core_slots": int(args.core_slots) if core_codes else 0,
            "corr_with_core": bool(args.corr_with_core) if core_codes else False,
            "smooth": int(args.smooth),
            "corr_lookback": int(args.corr_lookback),
            "corr_threshold": float(args.corr_threshold),
            "buffer": int(args.buffer),
            "trades": int(executed),
            "keep_ratio": float(executed / base_trades) if base_trades else np.nan,
            "total_return": float(total_return),
            "cagr": float(cagr),
            "cagr_diff": float(cagr - base_cagr),
            "max_drawdown": float(max_dd),
            "dd_worse": float(max_dd - base_dd),
            "calmar": float(metrics.get("calmar", np.nan)),
            "ulcer_index": float(metrics.get("ulcer_index", np.nan)),
            "max_tuw_days": float(metrics.get("max_tuw_days", np.nan)),
            "avg_tuw_days": float(metrics.get("avg_tuw_days", np.nan)),
            "recovery_days_from_trough": float(metrics.get("recovery_days_from_trough", np.nan))
            if pd.notna(metrics.get("recovery_days_from_trough", np.nan))
            else np.nan,
            "tuw_days_peak_to_recover": float(metrics.get("tuw_days_peak_to_recover", np.nan))
            if pd.notna(metrics.get("tuw_days_peak_to_recover", np.nan))
            else np.nan,
            "turnover_per_rebalance": float(turnover_avg),
            "cagr_2010_2018": float(cagr_early),
            "cagr_2019_2025": float(cagr_late),
            "cagr_2019_2021": float(cagr_2019_2021),
            "cagr_2022_2025": float(cagr_2022_2025),
            "cagr_min_2019_split": float(cagr_min_2019_split),
        }
        for f in FEATURES:
            row[f"w_{f}"] = float(w.get(f, 0.0))
        rows.append(row)

    results = pd.DataFrame(rows)
    results = results.sort_values(["cagr", "trades"], ascending=[False, True]).reset_index(drop=True)

    # 约束：不牺牲CAGR（允许微小容忍），且回撤别恶化太多
    cagr_tol = float(args.cagr_tol)
    dd_worse = float(args.dd_worse)
    feasible = results[
        (results["cagr"] >= base_cagr - cagr_tol)
        & (results["max_drawdown"] >= base_dd - dd_worse)
        & np.isfinite(results["cagr"])
        & np.isfinite(results["max_drawdown"])
    ].copy()
    feasible = feasible.sort_values(["trades", "cagr"], ascending=[True, False]).reset_index(drop=True)

    if feasible.empty:
        print("\n[WARN] 在当前约束下未找到可行解；请放宽 --cagr-tol 或 --dd-worse，或增大 --trials。")
        best_row = results.iloc[0].to_dict()
    else:
        feasible_pick = feasible
        max_trades = int(args.max_trades)
        if max_trades > 0:
            feasible_pick = feasible_pick[feasible_pick["trades"] <= max_trades].copy()
            if feasible_pick.empty:
                print(f"\n[WARN] 在 --max-trades={max_trades} 下无可行解，已回退到不设交易上限。")
                feasible_pick = feasible
            best_row = feasible_pick.sort_values(["cagr", "trades"], ascending=[False, True]).iloc[0].to_dict()
        else:
            best_row = feasible_pick.iloc[0].to_dict()

    best_weights = {f: float(best_row.get(f"w_{f}", 0.0)) for f in FEATURES}
    best_weights = normalize_weights(best_weights)

    def weights_from_row(row: Dict[str, float]) -> Dict[str, float]:
        w = {f: float(row.get(f"w_{f}", 0.0)) for f in FEATURES}
        return normalize_weights(w)

    # 多目标汇总：在“可行解(约束集)”内做均衡解选择（maximin/mean/ideal-distance）
    mo_src = feasible if not feasible.empty else results
    mo_work = mo_src.copy()
    mo_work["dd_mag"] = -pd.to_numeric(mo_work["max_drawdown"], errors="coerce")
    objectives = {
        "cagr": True,
        "dd_mag": False,
        "trades": False,
        "turnover_per_rebalance": False,
    }
    if str(args.eval) == "mtm":
        objectives.update(
            {
                "max_tuw_days": False,
                "recovery_days_from_trough": False,
                "ulcer_index": False,
            }
        )
    mo_scored, mo_norm_cols = add_multiobjective_scores(mo_work, objectives)
    if not mo_scored.empty:
        mo_scored = mo_scored.sort_values(["mo_min", "mo_mean", "cagr"], ascending=[False, False, False]).reset_index(drop=True)
    mo_top200 = mo_scored.head(200) if not mo_scored.empty else pd.DataFrame()

    mo_best_rows: Dict[str, Dict[str, float]] = {}
    if not mo_scored.empty:
        mo_best_rows["mo_maximin"] = (
            mo_scored.sort_values(["mo_min", "mo_mean", "cagr"], ascending=[False, False, False]).iloc[0].to_dict()
        )
        mo_best_rows["mo_mean"] = (
            mo_scored.sort_values(["mo_mean", "mo_min", "cagr"], ascending=[False, False, False]).iloc[0].to_dict()
        )
        mo_best_rows["mo_l2"] = mo_scored.sort_values(["mo_l2", "mo_min", "cagr"], ascending=[False, False, False]).iloc[0].to_dict()

    best_trial = int(best_row.get("trial", -1))
    best_row_scored = best_row
    if not mo_scored.empty and best_trial >= 0 and "trial" in mo_scored.columns:
        hit = mo_scored[mo_scored["trial"] == best_trial]
        if not hit.empty:
            best_row_scored = hit.iloc[0].to_dict()

    def summarize_candidate(method: str, row: Dict[str, float]) -> Dict[str, float]:
        out: Dict[str, float] = {
            "method": method,
            "trial": int(row.get("trial", -1)),
            "trades": float(row.get("trades", np.nan)),
            "cagr": float(row.get("cagr", np.nan)),
            "max_drawdown": float(row.get("max_drawdown", np.nan)),
            "dd_mag": float(row.get("dd_mag", -float(row.get("max_drawdown", np.nan))))
            if pd.notna(row.get("max_drawdown", np.nan))
            else np.nan,
            "turnover_per_rebalance": float(row.get("turnover_per_rebalance", np.nan)),
            "mo_min": float(row.get("mo_min", np.nan)),
            "mo_mean": float(row.get("mo_mean", np.nan)),
            "mo_l2": float(row.get("mo_l2", np.nan)),
        }
        if str(args.eval) == "mtm":
            out.update(
                {
                    "calmar": float(row.get("calmar", np.nan)),
                    "ulcer_index": float(row.get("ulcer_index", np.nan)),
                    "max_tuw_days": float(row.get("max_tuw_days", np.nan)),
                    "recovery_days_from_trough": float(row.get("recovery_days_from_trough", np.nan)),
                }
            )
        return out

    multi_best_rows = [summarize_candidate("constraint_min_trades", best_row_scored)]
    for k, r in mo_best_rows.items():
        multi_best_rows.append(summarize_candidate(k, r))
    multi_best = pd.DataFrame(multi_best_rows)

    if str(args.eval) == "mtm":
        best_equity, best_sel, best_metrics, best_trades, best_turnover, best_by_year = simulate_periodic_pool_mtm(
            trades=trades,
            indicators=indicators,
            trading_dates=calendar,
            rebalance_dates=rebalance_dates,
            rebalance_map=rebalance_map,
            universe=universe,
            pool_size=int(args.pool_size),
            weights=best_weights,
            corr_lookback=int(args.corr_lookback),
            corr_threshold=float(args.corr_threshold),
            buffer=int(args.buffer),
            close_matrix=close_matrix,
            trade_lookup_idx=trade_lookup_idx,
            date_to_idx=date_to_idx,
            ranked_by_rebalance=ranked_by_rebalance,
            corr_by_rebalance=corr_by_rebalance,
            eligible_by_rebalance=eligible_by_rebalance,
            core_codes=core_codes,
            core_slots=int(args.core_slots),
            corr_skip_core=(not bool(args.corr_with_core)) if int(args.core_slots) > 0 else False,
            score_keep_delta=float(args.score_keep_delta),
        )
        best_total = float(best_metrics["total_return"])
        best_cagr = float(best_metrics["cagr"])
        best_dd = float(best_metrics["max_drawdown"])
    else:
        best_equity, best_sel, best_total, best_cagr, best_dd, best_trades, best_turnover, best_by_year = simulate_periodic_pool(
            trades=trades,
            indicators=indicators,
            trading_dates=calendar,
            rebalance_dates=rebalance_dates,
            rebalance_map=rebalance_map,
            universe=universe,
            pool_size=int(args.pool_size),
            weights=best_weights,
            corr_lookback=int(args.corr_lookback),
            corr_threshold=float(args.corr_threshold),
            buffer=int(args.buffer),
            trade_lookup=trade_lookup,
            ranked_by_rebalance=ranked_by_rebalance,
            corr_by_rebalance=corr_by_rebalance,
            eligible_by_rebalance=eligible_by_rebalance,
            core_codes=core_codes,
            core_slots=int(args.core_slots),
            corr_skip_core=(not bool(args.corr_with_core)) if int(args.core_slots) > 0 else False,
            score_keep_delta=float(args.score_keep_delta),
        )

    if int(args.max_trades) > 0:
        print(f"\n=== 最优（按约束：CAGR不降 & 回撤可控；且 trades<= {int(args.max_trades)} 时优先CAGR） ===")
    else:
        print("\n=== 最优（按约束：CAGR不降 & 回撤可控，优先最少交易数） ===")
    print(
        f"{args.frequency} pool={args.pool_size} trades={best_trades} keep={best_trades/base_trades*100:.1f}% "
        f"CAGR={fmt_pct(best_cagr)} diff={fmt_pct(best_cagr-base_cagr)} maxDD={fmt_pct(best_dd)} "
        f"turnover/reb={best_turnover:.2f}"
    )
    if str(args.eval) == "mtm":
        print(
            f"Calmar={best_metrics['calmar']:.2f} Ulcer={best_metrics['ulcer_index']:.4f} "
            f"MaxTUW={best_metrics['max_tuw_days']:.0f}d RecFromTrough={best_metrics['recovery_days_from_trough']}"
        )
    print("weights:", {k: round(v, 3) for k, v in best_weights.items()})

    extra_runs: Dict[str, Dict[str, float]] = {}
    extra_equities: Dict[str, pd.DataFrame] = {}
    extra_selections: Dict[str, pd.DataFrame] = {}
    extra_summaries: List[Dict[str, float]] = []

    seen_trials: set[int] = set()
    for name, row in mo_best_rows.items():
        trial = int(row.get("trial", -1))
        if trial < 0 or trial == best_trial or trial in seen_trials:
            continue
        seen_trials.add(trial)
        w = weights_from_row(row)
        extra_runs[name] = w

    # 额外输出：多目标均衡解（若与约束最优不同，则补充 equity/selection 方便对比）
    for name, w in extra_runs.items():
        if str(args.eval) == "mtm":
            eq, sel, met, trd, to, byy = simulate_periodic_pool_mtm(
                trades=trades,
                indicators=indicators,
                trading_dates=calendar,
                rebalance_dates=rebalance_dates,
                rebalance_map=rebalance_map,
                universe=universe,
                pool_size=int(args.pool_size),
                weights=w,
                corr_lookback=int(args.corr_lookback),
                corr_threshold=float(args.corr_threshold),
                buffer=int(args.buffer),
                close_matrix=close_matrix,
                trade_lookup_idx=trade_lookup_idx,
                date_to_idx=date_to_idx,
                ranked_by_rebalance=ranked_by_rebalance,
                corr_by_rebalance=corr_by_rebalance,
                eligible_by_rebalance=eligible_by_rebalance,
                core_codes=core_codes,
                core_slots=int(args.core_slots),
                corr_skip_core=(not bool(args.corr_with_core)) if int(args.core_slots) > 0 else False,
                score_keep_delta=float(args.score_keep_delta),
            )
            extra_equities[name] = eq
            extra_selections[name] = sel
            extra_summaries.append(
                {
                    "method": name,
                    "trades": float(trd),
                    "cagr": float(met.get("cagr", np.nan)),
                    "max_drawdown": float(met.get("max_drawdown", np.nan)),
                    "calmar": float(met.get("calmar", np.nan)),
                    "ulcer_index": float(met.get("ulcer_index", np.nan)),
                    "max_tuw_days": float(met.get("max_tuw_days", np.nan)),
                    "recovery_days_from_trough": float(met.get("recovery_days_from_trough", np.nan)),
                    "turnover_per_rebalance": float(to),
                    **{f"w_{k}": float(w.get(k, 0.0)) for k in FEATURES},
                }
            )
        else:
            eq, sel, tot, cgr, dd, trd, to, byy = simulate_periodic_pool(
                trades=trades,
                indicators=indicators,
                trading_dates=calendar,
                rebalance_dates=rebalance_dates,
                rebalance_map=rebalance_map,
                universe=universe,
                pool_size=int(args.pool_size),
                weights=w,
                corr_lookback=int(args.corr_lookback),
                corr_threshold=float(args.corr_threshold),
                buffer=int(args.buffer),
                trade_lookup=trade_lookup,
                ranked_by_rebalance=ranked_by_rebalance,
                corr_by_rebalance=corr_by_rebalance,
                eligible_by_rebalance=eligible_by_rebalance,
                core_codes=core_codes,
                core_slots=int(args.core_slots),
                corr_skip_core=(not bool(args.corr_with_core)) if int(args.core_slots) > 0 else False,
                score_keep_delta=float(args.score_keep_delta),
            )
            extra_equities[name] = eq
            extra_selections[name] = sel
            extra_summaries.append(
                {
                    "method": name,
                    "trades": float(trd),
                    "cagr": float(cgr),
                    "max_drawdown": float(dd),
                    "turnover_per_rebalance": float(to),
                    **{f"w_{k}": float(w.get(k, 0.0)) for k in FEATURES},
                }
            )

    # 敏感性测试：单因子权重±20%（归一化）
    sens_rows = []
    deltas = [-0.2, -0.1, 0.0, 0.1, 0.2]
    for f in FEATURES:
        for dlt in deltas:
            w2 = dict(best_weights)
            w2[f] = max(0.0, w2[f] * (1.0 + dlt))
            w2 = normalize_weights(w2)
            if str(args.eval) == "mtm":
                eq, sel, met, trd, to, _ = simulate_periodic_pool_mtm(
                    trades=trades,
                    indicators=indicators,
                    trading_dates=calendar,
                    rebalance_dates=rebalance_dates,
                    rebalance_map=rebalance_map,
                    universe=universe,
                    pool_size=int(args.pool_size),
                    weights=w2,
                    corr_lookback=int(args.corr_lookback),
                    corr_threshold=float(args.corr_threshold),
                    buffer=int(args.buffer),
                    close_matrix=close_matrix,
                    trade_lookup_idx=trade_lookup_idx,
                    date_to_idx=date_to_idx,
                    ranked_by_rebalance=ranked_by_rebalance,
                    corr_by_rebalance=corr_by_rebalance,
                    eligible_by_rebalance=eligible_by_rebalance,
                    core_codes=core_codes,
                    core_slots=int(args.core_slots),
                    corr_skip_core=(not bool(args.corr_with_core)) if int(args.core_slots) > 0 else False,
                    score_keep_delta=float(args.score_keep_delta),
                )
                tot = float(met["total_return"])
                cgr = float(met["cagr"])
                dd = float(met["max_drawdown"])
            else:
                eq, sel, tot, cgr, dd, trd, to, _ = simulate_periodic_pool(
                    trades=trades,
                    indicators=indicators,
                    trading_dates=calendar,
                    rebalance_dates=rebalance_dates,
                    rebalance_map=rebalance_map,
                    universe=universe,
                    pool_size=int(args.pool_size),
                    weights=w2,
                    corr_lookback=int(args.corr_lookback),
                    corr_threshold=float(args.corr_threshold),
                    buffer=int(args.buffer),
                    trade_lookup=trade_lookup,
                    ranked_by_rebalance=ranked_by_rebalance,
                    corr_by_rebalance=corr_by_rebalance,
                    eligible_by_rebalance=eligible_by_rebalance,
                    core_codes=core_codes,
                    core_slots=int(args.core_slots),
                    corr_skip_core=(not bool(args.corr_with_core)) if int(args.core_slots) > 0 else False,
                    score_keep_delta=float(args.score_keep_delta),
                )
            sens_rows.append(
                {
                    "feature": f,
                    "delta": dlt,
                    "trades": trd,
                    "cagr": cgr,
                    "cagr_diff": cgr - base_cagr,
                    "max_drawdown": dd,
                    "dd_worse": dd - base_dd,
                    "turnover_per_rebalance": to,
                    **{f"w_{k}": float(w2.get(k, 0.0)) for k in FEATURES},
                }
            )

    sensitivity = pd.DataFrame(sens_rows)
    sensitivity = sensitivity.sort_values(["feature", "delta"]).reset_index(drop=True)

    output_path = args.output
    if not output_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"轮动评分权重优化_{args.frequency}_{ts}.xlsx"

    topn = results.head(200)
    topn_feasible = feasible.head(200) if not feasible.empty else pd.DataFrame()

    pareto_sets: Dict[str, pd.DataFrame] = {
        # CAGR vs frequency / risk / turnover
        "pareto_cagr_trades": pareto_front_2d(results, "cagr", "trades", maximize_x=True, maximize_y=False),
        "pareto_cagr_dd": pareto_front_2d(results, "cagr", "max_drawdown", maximize_x=True, maximize_y=True),
        "pareto_cagr_turnover": pareto_front_2d(results, "cagr", "turnover_per_rebalance", maximize_x=True, maximize_y=False),
    }
    if str(args.eval) == "mtm":
        pareto_sets.update(
            {
                "pareto_cagr_tuw": pareto_front_2d(results, "cagr", "max_tuw_days", maximize_x=True, maximize_y=False),
                "pareto_cagr_recover": pareto_front_2d(
                    results, "cagr", "recovery_days_from_trough", maximize_x=True, maximize_y=False
                ),
                "pareto_calmar_trades": pareto_front_2d(results, "calmar", "trades", maximize_x=True, maximize_y=False),
            }
        )

    pareto_feasible_sets: Dict[str, pd.DataFrame] = {}
    if not feasible.empty:
        pareto_feasible_sets = {
            "paretoF_cagr_trades": pareto_front_2d(feasible, "cagr", "trades", maximize_x=True, maximize_y=False),
            "paretoF_cagr_dd": pareto_front_2d(feasible, "cagr", "max_drawdown", maximize_x=True, maximize_y=True),
            "paretoF_cagr_turnover": pareto_front_2d(feasible, "cagr", "turnover_per_rebalance", maximize_x=True, maximize_y=False),
        }
        if str(args.eval) == "mtm":
            pareto_feasible_sets.update(
                {
                    "paretoF_cagr_tuw": pareto_front_2d(feasible, "cagr", "max_tuw_days", maximize_x=True, maximize_y=False),
                    "paretoF_cagr_recover": pareto_front_2d(
                        feasible, "cagr", "recovery_days_from_trough", maximize_x=True, maximize_y=False
                    ),
                    "paretoF_calmar_trades": pareto_front_2d(feasible, "calmar", "trades", maximize_x=True, maximize_y=False),
                }
            )

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        pd.DataFrame(
            [
                {
                    "baseline_universe": len(universe),
                    "baseline_trades": base_trades,
                    "baseline_total_return": base_total,
                    "baseline_cagr": base_cagr,
                    "baseline_max_drawdown": base_dd,
                    "baseline_calmar": compute_mtm_metrics(base_equity.set_index("date")["equity"])["calmar"] if str(args.eval) == "mtm" else np.nan,
                    "baseline_ulcer": compute_mtm_metrics(base_equity.set_index("date")["equity"])["ulcer_index"] if str(args.eval) == "mtm" else np.nan,
                    "baseline_max_tuw_days": compute_mtm_metrics(base_equity.set_index("date")["equity"])["max_tuw_days"] if str(args.eval) == "mtm" else np.nan,
                    "baseline_recovery_days_from_trough": compute_mtm_metrics(base_equity.set_index("date")["equity"])["recovery_days_from_trough"] if str(args.eval) == "mtm" else np.nan,
                    "baseline_cagr_2010_2018": base_cagr_early,
                    "baseline_cagr_2019_2025": base_cagr_late,
                    "baseline_cagr_2019_2021": base_cagr_2019_2021,
                    "baseline_cagr_2022_2025": base_cagr_2022_2025,
                    "baseline_cagr_min_2019_split": base_cagr_min_2019_split,
                    "date_start": str(start.date()),
                    "date_end": str(end.date()),
                    "eval_mode": str(args.eval),
                    "frequency": str(args.frequency),
                    "rebalance_timing": str(args.rebalance_timing),
                    "pool_size": int(args.pool_size),
                    "universe_xlsx": str(args.universe_xlsx),
                    "universe_sheet": str(args.universe_sheet),
                    "universe_expect_min": float(args.universe_expect_min),
                    "universe_sig": str(args.universe_sig),
                    "exclude": ",".join(exclude),
                    "core": ",".join(core_codes[: int(args.core_slots)]) if core_codes else "",
                    "core_slots": int(args.core_slots),
                    "corr_with_core": bool(args.corr_with_core) if int(args.core_slots) > 0 else False,
                    "smooth": int(args.smooth),
                    "poshold_source": str(args.poshold_source),
                    "position_hold_threshold": float(args.position_hold_threshold),
                    "corr_lookback": int(args.corr_lookback),
                    "corr_threshold": float(args.corr_threshold),
                    "buffer": int(args.buffer),
                    "elig_min_trades": int(args.elig_min_trades),
                    "trials": int(args.trials),
                    "alpha": float(args.alpha),
                    "cagr_tol": float(args.cagr_tol),
                    "dd_worse_allow": float(args.dd_worse),
                    "max_trades": int(args.max_trades),
                }
            ]
        ).to_excel(writer, sheet_name="baseline", index=False)

        pd.DataFrame({"code": universe}).to_excel(writer, sheet_name="universe", index=False)
        base_equity.to_excel(writer, sheet_name="baseline_equity", index=False)
        results.to_excel(writer, sheet_name="search_all", index=False)
        topn.to_excel(writer, sheet_name="top200", index=False)
        if not topn_feasible.empty:
            topn_feasible.to_excel(writer, sheet_name="top200_feasible", index=False)

        pd.DataFrame([{"feature": k, "weight": v} for k, v in best_weights.items()]).to_excel(writer, sheet_name="best_weights", index=False)
        best_equity.to_excel(writer, sheet_name="best_equity", index=False)
        best_sel.to_excel(writer, sheet_name="best_selection", index=False)
        best_by_year.rename("trades").reset_index().rename(columns={"index": "year"}).to_excel(writer, sheet_name="best_trades_by_year", index=False)
        sensitivity.to_excel(writer, sheet_name="sensitivity", index=False)

        multi_best.to_excel(writer, sheet_name="multi_best", index=False)
        if mo_top200 is not None and not mo_top200.empty:
            mo_top200.to_excel(writer, sheet_name="multi_top200", index=False)
        if extra_summaries:
            pd.DataFrame(extra_summaries).to_excel(writer, sheet_name="multi_extra", index=False)
        for name, eq in extra_equities.items():
            eq.to_excel(writer, sheet_name=f"{name}_equity"[:31], index=False)
        for name, sel in extra_selections.items():
            sel.to_excel(writer, sheet_name=f"{name}_selection"[:31], index=False)

        for name, d in pareto_sets.items():
            if d is not None and not d.empty:
                d.to_excel(writer, sheet_name=name[:31], index=False)
        for name, d in pareto_feasible_sets.items():
            if d is not None and not d.empty:
                d.to_excel(writer, sheet_name=name[:31], index=False)

    print(f"\n已保存: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
