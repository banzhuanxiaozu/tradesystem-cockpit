"""
趋势流动性比例（全市场状态变量）与 ETF/指数轮动策略结合：B -> A -> (B+A)

你现有的轮动选池是“横截面排名打分”，而趋势流动性比例是全市场单值：
- 不能直接作为横截面因子（同一天对所有指数都一样，rank 不变）
- 正确用法应是：作为“状态变量”，去条件化(conditional)策略参数/权重

本脚本按你的顺序做 3 组实验，并输出 Excel 报告：
1) B：用趋势流动性比例构造连续状态 m(t)，动态调节 buffer / score_keep_delta（粘性参数）
2) A：用 m(t) 在两套权重之间做混合（mixture of experts），训练 w_trend（w_def 固定为当前稳健权重）
3) B + A：同时启用

口径：
- 调仓频率：季度
- 决策时点：period_end（上一季最后交易日收盘后，决定下一季池子）
- 训练窗：2019-01-01..2021-12-31
- 测试窗：2022-01-01..2025-12-31（冻结）
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf


def _sigmoid(x: float) -> float:
    if not np.isfinite(x):
        return 0.5
    # clamp to avoid overflow
    x = float(np.clip(x, -10.0, 10.0))
    return float(1.0 / (1.0 + math.exp(-x)))


def _normalize_weights(w: Dict[str, float]) -> Dict[str, float]:
    out = {str(k): float(v) for k, v in w.items() if float(v) > 0 and str(k)}
    s = float(sum(out.values()))
    if s <= 0:
        return {k: 1.0 / len(out) for k in out} if out else {}
    return {k: float(v) / s for k, v in out.items()}


@dataclass(frozen=True)
class MacroSeries:
    tlr: pd.Series  # level
    tlr_z: pd.Series
    d20: pd.Series
    d20_z: pd.Series

    def m(self, *, shift: float = 0.0) -> pd.Series:
        """
        连续市场状态变量 m∈(0,1)：
        - 经验上，本策略在“趋势参与度极端化”时更顺（很低/很高都可能好），中间段更容易噪音。
          因此用 |tlr_z| 表达“偏离中枢的程度”（越极端越强）。
        - d20_z>0 表达“趋势流动性在扩散/加速”（只取正向，负向不加分）。
        - raw = |tlr_z| + max(0, d20_z)
        - m = sigmoid(raw - shift)，shift 建议用训练窗 raw 的中位数，让 m 在训练窗更居中。
        """

        raw = self.tlr_z.abs().fillna(0.0) + self.d20_z.clip(lower=0.0).fillna(0.0)
        return (raw - float(shift)).apply(_sigmoid).astype(float)


def load_macro_series(path_tlr: str) -> MacroSeries:
    tlr = pd.read_pickle(path_tlr)
    if isinstance(tlr, pd.DataFrame):
        tlr = tlr.iloc[:, 0]
    tlr = pd.to_numeric(tlr, errors="coerce")
    tlr.index = pd.to_datetime(tlr.index)
    tlr = tlr.sort_index().dropna()

    # 20 trading days delta (use row shift as trading-day approximation)
    d20 = tlr - tlr.shift(20)

    # zscores with trailing 252 trading days
    mu = tlr.rolling(252, min_periods=100).mean()
    sd = tlr.rolling(252, min_periods=100).std()
    tlr_z = (tlr - mu) / sd

    mu2 = d20.rolling(252, min_periods=100).mean()
    sd2 = d20.rolling(252, min_periods=100).std()
    d20_z = (d20 - mu2) / sd2

    return MacroSeries(tlr=tlr, tlr_z=tlr_z, d20=d20, d20_z=d20_z)


def load_series(path: str) -> pd.Series:
    s = pd.read_pickle(path)
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce")
    s.index = pd.to_datetime(s.index)
    return s.sort_index().dropna()


def build_macro_m_kama_regime(
    *,
    ratio: pd.Series,
    kama: pd.Series,
    low_z: float,
    high_z: float,
    slope_days: int,
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    用「趋势流动性比例」与其 KAMA 做状态变量 m(t)∈(0,1)：
    - 低位拐头（赔率大）：ratio 处于低位(z<low_z) 且 ratio>KAMA 且 KAMA 斜率为正 → m高
    - 高位延续（趋势可续）：ratio>KAMA 且 KAMA斜率为正 → m偏高
    - 高位回落（风险）：ratio 处于高位(z>high_z) 且 (ratio<KAMA 或 KAMA斜率为负) → m低
    - 其余：中性/震荡 → m居中
    """

    ratio = ratio.sort_index()
    kama = kama.sort_index().reindex(ratio.index).ffill()

    mu = ratio.rolling(252, min_periods=100).mean()
    sd = ratio.rolling(252, min_periods=100).std()
    z = (ratio - mu) / sd

    spread = ratio - kama
    kama_slope = kama.diff(int(slope_days))

    above = spread > 0
    up = kama_slope > 0
    low = z < float(low_z)
    high = z > float(high_z)

    regime = pd.Series("neutral", index=ratio.index, dtype=object)
    regime.loc[~above & ~up] = "winter"
    regime.loc[above & up] = "summer"
    regime.loc[low & above & up] = "spring"
    regime.loc[high & (~above | ~up)] = "autumn"

    m = pd.Series(0.5, index=ratio.index, dtype=float)
    m.loc[regime == "winter"] = 0.30
    m.loc[regime == "neutral"] = 0.50
    m.loc[regime == "summer"] = 0.70
    m.loc[regime == "spring"] = 0.90
    m.loc[regime == "autumn"] = 0.15
    m = m.clip(0.01, 0.99)

    table = pd.DataFrame(
        {
            "ratio": ratio,
            "kama": kama,
            "z252": z,
            "spread": spread,
            "kama_slope": kama_slope,
            "regime": regime,
            "m": m,
        }
    )
    return m, table


def asof_align(series: pd.Series, dates: List[pd.Timestamp]) -> pd.Series:
    """对齐到 dates：取 <=date 的最后可用值（Series必须已按时间升序）"""
    s = series.sort_index()
    idx = s.index.values
    vals = s.values
    dt = pd.to_datetime(pd.Index(dates)).values.astype("datetime64[ns]")
    pos = np.searchsorted(idx, dt, side="right") - 1
    out = np.full(len(dt), np.nan)
    ok = pos >= 0
    out[ok] = vals[pos[ok]]
    return pd.Series(out, index=pd.to_datetime(dates))


def build_dynamic_params(
    decision_dates: List[pd.Timestamp],
    macro_m: pd.Series,
    *,
    base_buffer: int,
    base_delta: float,
    buffer_amp: int,
    delta_amp: float,
    center: float = 1.0,
    base_min_hold: int = 0,
    min_hold_amp: int = 0,
) -> Tuple[Dict[pd.Timestamp, int], Dict[pd.Timestamp, float], Dict[pd.Timestamp, int], pd.DataFrame]:
    """
    B：动态调节粘性参数
    - buffer_t = base_buffer + round(buffer_amp * (center - m))
    - delta_t  = base_delta  +       delta_amp  * (center - m)

    说明：
    - center=1.0：单边“更粘”（与旧版一致，等价于 *(1-m)）
    - center=0.5：围绕0.5对称（m高更激进，m低更保守）
    """

    rows = []
    buffer_map: Dict[pd.Timestamp, int] = {}
    delta_map: Dict[pd.Timestamp, float] = {}
    min_hold_map: Dict[pd.Timestamp, int] = {}

    for d in pd.to_datetime(decision_dates):
        m = float(macro_m.get(d, np.nan))
        if not np.isfinite(m):
            m = 0.5
        diff = float(center) - float(m)
        buf = int(max(0, int(base_buffer) + int(round(float(buffer_amp) * diff))))
        delt = float(max(0.0, float(base_delta) + float(delta_amp) * diff))
        mh = int(max(0, int(base_min_hold) + int(round(float(min_hold_amp) * diff))))
        buffer_map[pd.to_datetime(d)] = buf
        delta_map[pd.to_datetime(d)] = delt
        min_hold_map[pd.to_datetime(d)] = mh
        rows.append(
            {
                "decision_date": pd.to_datetime(d),
                "m": m,
                "buffer": buf,
                "score_keep_delta": delt,
                "min_hold_rebalances": mh,
            }
        )

    df = pd.DataFrame(rows).sort_values("decision_date").reset_index(drop=True)
    return buffer_map, delta_map, min_hold_map, df


def simulate_rotation(
    *,
    prep: wf.WindowPrep,
    weights: Dict[str, float],
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    score_keep_delta: float,
    min_hold_rebalances: int = 0,
    weights_by_decision: Optional[Dict[pd.Timestamp, Dict[str, float]]] = None,
    buffer_by_decision: Optional[Dict[pd.Timestamp, int]] = None,
    delta_by_decision: Optional[Dict[pd.Timestamp, float]] = None,
    min_hold_by_decision: Optional[Dict[pd.Timestamp, int]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float], int, float, pd.Series]:
    return ors.simulate_periodic_pool_mtm(
        trades=prep.trades_eval,
        indicators=prep.indicators,
        trading_dates=prep.calendar,
        rebalance_dates=prep.rebalance_dates,
        universe=prep.universe,
        pool_size=int(pool_size),
        weights=weights,
        corr_lookback=int(corr_lookback),
        corr_threshold=float(corr_threshold),
        buffer=int(buffer),
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        ranked_by_rebalance=prep.ranked_by_decision,
        corr_by_rebalance=prep.corr_by_decision,
        eligible_by_rebalance=prep.eligible_by_decision,
        core_codes=[],
        core_slots=int(core_slots),
        corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(score_keep_delta),
        min_hold_rebalances=int(min_hold_rebalances),
        weights_by_rebalance=weights_by_decision,
        buffer_by_rebalance=buffer_by_decision,
        score_keep_delta_by_rebalance=delta_by_decision,
        min_hold_rebalances_by_rebalance=min_hold_by_decision,
    )


def train_w_trend(
    *,
    prep_train: wf.WindowPrep,
    w_def: Dict[str, float],
    macro_m_by_decision: pd.Series,
    mix_strength: float,
    trials: int,
    alpha: float,
    seed: int,
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    score_keep_delta: float,
    min_hold_rebalances: int = 0,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    A：固定 w_def（当前稳健权重），随机搜索 w_trend，使得：
    w_eff(t) = normalize((1-m(t))*w_def + m(t)*w_trend)
    在训练窗表现最好（默认最大CAGR，平手取更少trades）
    """

    rng = np.random.default_rng(int(seed))
    rows = []

    decision_dates = list(prep_train.decision_dates)
    m_raw = macro_m_by_decision.reindex(pd.to_datetime(decision_dates)).fillna(0.5).astype(float)
    lam = float(np.clip(float(mix_strength), 0.0, 1.0))
    # 防止“权重被宏观因子过度拉扯”：m_eff = 0.5 + λ*(m-0.5)
    m = (0.5 + lam * (m_raw - 0.5)).clip(0.0, 1.0).astype(float)

    # baseline: w_def only
    w_def = _normalize_weights(w_def)
    weights_by_def = {d: w_def for d in decision_dates}
    _, _, met0, trades0, _, _ = simulate_rotation(
        prep=prep_train,
        weights=w_def,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        weights_by_decision=weights_by_def,
    )
    base_cagr = float(met0.get("cagr", np.nan))

    if int(trials) <= 0:
        # 允许“只跑B，不跑A”：A=固定w_def（等价不启用权重混合）
        empty = pd.DataFrame(
            columns=[
                "trial",
                "cagr",
                "max_drawdown",
                "calmar",
                "trades",
                "turnover_per_rebalance",
                "cagr_diff_vs_def",
            ]
            + [f"w_trend_{k}" for k in w_def.keys()]
        )
        return dict(w_def), empty

    for i in range(int(trials)):
        w_tr = ors.normalize_weights(ors.dirichlet_weights(rng, list(w_def.keys()), alpha=float(alpha)))
        weights_by_decision: Dict[pd.Timestamp, Dict[str, float]] = {}
        for d in decision_dates:
            mm = float(m.get(pd.to_datetime(d), 0.5))
            w_eff = {k: (1.0 - mm) * float(w_def.get(k, 0.0)) + mm * float(w_tr.get(k, 0.0)) for k in w_def.keys()}
            weights_by_decision[pd.to_datetime(d)] = _normalize_weights(w_eff)

        _, _, met, executed, turnover, _ = simulate_rotation(
            prep=prep_train,
            weights=w_def,  # unused when weights_by_decision provided, but kept for API兼容
            pool_size=pool_size,
            core_slots=core_slots,
            corr_with_core=corr_with_core,
            corr_lookback=corr_lookback,
            corr_threshold=corr_threshold,
            buffer=buffer,
            score_keep_delta=score_keep_delta,
            min_hold_rebalances=min_hold_rebalances,
            weights_by_decision=weights_by_decision,
        )

        rows.append(
            {
                "trial": i,
                "cagr": float(met.get("cagr", np.nan)),
                "max_drawdown": float(met.get("max_drawdown", np.nan)),
                "calmar": float(met.get("calmar", np.nan)),
                "trades": int(executed),
                "turnover_per_rebalance": float(turnover),
                "cagr_diff_vs_def": float(met.get("cagr", np.nan)) - base_cagr,
                **{f"w_trend_{k}": float(w_tr.get(k, 0.0)) for k in w_def.keys()},
            }
        )

    df = pd.DataFrame(rows)
    df = df[np.isfinite(df["cagr"]) & np.isfinite(df["max_drawdown"])].copy()
    df = df.sort_values(["cagr", "trades"], ascending=[False, True]).reset_index(drop=True)

    best = df.iloc[0].to_dict() if not df.empty else {}
    w_trend = {k: float(best.get(f"w_trend_{k}", 0.0)) for k in w_def.keys()}
    w_trend = _normalize_weights(w_trend)
    return w_trend, df


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--params", default="归档_20260106_稳健版/params/u37_posStable_buffer4_delta005_no_sac_cagr.json")
    p.add_argument("--trades", default="交易明细_20260103_211114.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--trend-liquidity", default="总量策略/data/market_indicators/trend_liquidity_ratio_latest.pkl")
    p.add_argument("--trend-liquidity-kama", default="总量策略/data/market_indicators/trend_liquidity_ratio_kama_latest.pkl")
    p.add_argument(
        "--macro-mode",
        choices=["raw_extreme", "kama_regime"],
        default="raw_extreme",
        help="宏观状态变量m的构造方式：raw_extreme=|z|+max(0,Δ20_z)；kama_regime=ratio与KAMA的四态机",
    )
    p.add_argument("--train-start", default="2019-01-01")
    p.add_argument("--train-end", default="2021-12-31")
    p.add_argument("--test-start", default="2022-01-01")
    p.add_argument("--test-end", default="2025-12-31")
    p.add_argument("--kama-low-z", type=float, default=-0.8, help="kama_regime：低位阈值（ratio的252日zscore）")
    p.add_argument("--kama-high-z", type=float, default=0.8, help="kama_regime：高位阈值（ratio的252日zscore）")
    p.add_argument("--kama-slope-days", type=int, default=20, help="kama_regime：KAMA斜率窗口（交易日）")
    p.add_argument(
        "--b-buffer-amp",
        type=int,
        default=4,
        help="B：buffer 幅度（buffer=base + round(amp*(center-m))）",
    )
    p.add_argument(
        "--b-delta-amp",
        type=float,
        default=0.07,
        help="B：score_keep_delta 幅度（delta=base + amp*(center-m)）",
    )
    p.add_argument(
        "--b-minhold-amp",
        type=int,
        default=0,
        help="B：min_hold_rebalances 幅度（min_hold=base + round(amp*(center-m))；0=关闭）",
    )
    p.add_argument(
        "--b-center",
        type=float,
        default=1.0,
        help="B：将m映射到(buffer,Δ)时的中心点；1.0=单边更粘，0.5=围绕0.5对称（m高更激进）",
    )
    p.add_argument("--a-trials", type=int, default=800)
    p.add_argument("--a-alpha", type=float, default=1.0)
    p.add_argument("--a-mix-strength", type=float, default=0.35, help="A：宏观混合强度λ（0=不用A，1=全量使用m）")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="")
    args = p.parse_args()

    params = json.loads(Path(args.params).read_text(encoding="utf-8"))
    universe = [str(c) for c in params["universe"]]
    sel = params["selection"]

    frequency = str(params.get("frequency", "quarterly"))
    rebalance_timing = str(params.get("rebalance_timing", "period_end"))
    pool_size = int(params.get("pool_size", 4))
    core_slots = int(sel.get("core_slots", 3))
    buffer = int(sel.get("buffer", 4))
    score_keep_delta = float(sel.get("score_keep_delta", 0.05))
    min_hold_rebalances = int(sel.get("min_hold_rebalances", 0))
    corr_lookback = int(sel.get("corr_lookback", 250))
    corr_threshold = float(sel.get("corr_threshold", 0.9))
    corr_with_core = bool(sel.get("corr_with_core", True))

    w_def = _normalize_weights({k: float(v) for k, v in sel["weights"].items()})

    smooth_window = int(sel.get("smooth_window", 20))
    poshold_source = str(sel.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel.get("position_hold_threshold", 50.0))
    strat = sel.get("strategy_features", {}) if isinstance(sel.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 504))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    # data
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=smooth_window,
        poshold_source=poshold_source,
        position_hold_threshold=position_hold_threshold,
    )

    train_start = pd.to_datetime(args.train_start)
    train_end = pd.to_datetime(args.train_end)
    test_start = pd.to_datetime(args.test_start)
    test_end = pd.to_datetime(args.test_end)

    prep_train = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=train_start,
        end_cut=train_end,
        frequency=frequency,
        rebalance_timing=rebalance_timing,
        corr_lookback=corr_lookback,
        smooth_window=smooth_window,
        str_lookback_days=str_lookback_days,
        str_shrink_k=str_shrink_k,
        str_min_trades=str_min_trades,
        elig_min_trades=elig_min_trades,
    )
    prep_test = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=test_start,
        end_cut=test_end,
        frequency=frequency,
        rebalance_timing=rebalance_timing,
        corr_lookback=corr_lookback,
        smooth_window=smooth_window,
        str_lookback_days=str_lookback_days,
        str_shrink_k=str_shrink_k,
        str_min_trades=str_min_trades,
        elig_min_trades=elig_min_trades,
    )

    shift: float = float("nan")
    macro_table = pd.DataFrame()
    if str(args.macro_mode) == "raw_extreme":
        macro = load_macro_series(str(args.trend_liquidity))
        # 用训练窗的“raw中位数”做shift，避免 m 永远 >0.5（同时避免使用测试窗分布，减少未来信息偏差）
        raw_train = (macro.tlr_z.abs() + macro.d20_z.clip(lower=0.0)).loc[train_start:train_end].dropna()
        shift = float(raw_train.median()) if not raw_train.empty else 0.0
        macro_m_daily = macro.m(shift=shift)
        macro_table = pd.DataFrame(
            {
                "ratio": macro.tlr,
                "z252": macro.tlr_z,
                "d20": macro.d20,
                "d20_z": macro.d20_z,
                "m": macro_m_daily,
            }
        )
    else:
        ratio = load_series(str(args.trend_liquidity))
        kama = load_series(str(args.trend_liquidity_kama))
        macro_m_daily, macro_table = build_macro_m_kama_regime(
            ratio=ratio,
            kama=kama,
            low_z=float(args.kama_low_z),
            high_z=float(args.kama_high_z),
            slope_days=int(args.kama_slope_days),
        )

    # align to decision dates (asof)
    m_train = asof_align(macro_m_daily, prep_train.decision_dates)
    m_test = asof_align(macro_m_daily, prep_test.decision_dates)

    # baseline (no macro)
    base_train_eq, base_train_sel, base_train_met, base_train_trades, base_train_turn, _ = simulate_rotation(
        prep=prep_train,
        weights=w_def,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
    )
    base_test_eq, base_test_sel, base_test_met, base_test_trades, base_test_turn, _ = simulate_rotation(
        prep=prep_test,
        weights=w_def,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
    )

    # -------------------------
    # B: dynamic (buffer/delta/min_hold)
    # -------------------------
    b_buf_train, b_del_train, b_mh_train, b_table_train = build_dynamic_params(
        prep_train.decision_dates,
        m_train,
        base_buffer=buffer,
        base_delta=score_keep_delta,
        buffer_amp=int(args.b_buffer_amp),
        delta_amp=float(args.b_delta_amp),
        center=float(args.b_center),
        base_min_hold=min_hold_rebalances,
        min_hold_amp=int(args.b_minhold_amp),
    )
    b_buf_test, b_del_test, b_mh_test, b_table_test = build_dynamic_params(
        prep_test.decision_dates,
        m_test,
        base_buffer=buffer,
        base_delta=score_keep_delta,
        buffer_amp=int(args.b_buffer_amp),
        delta_amp=float(args.b_delta_amp),
        center=float(args.b_center),
        base_min_hold=min_hold_rebalances,
        min_hold_amp=int(args.b_minhold_amp),
    )

    b_train_eq, b_train_sel, b_train_met, b_train_trades, b_train_turn, _ = simulate_rotation(
        prep=prep_train,
        weights=w_def,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        buffer_by_decision=b_buf_train,
        delta_by_decision=b_del_train,
        min_hold_by_decision=b_mh_train,
    )
    b_test_eq, b_test_sel, b_test_met, b_test_trades, b_test_turn, _ = simulate_rotation(
        prep=prep_test,
        weights=w_def,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        buffer_by_decision=b_buf_test,
        delta_by_decision=b_del_test,
        min_hold_by_decision=b_mh_test,
    )

    # -------------------------
    # A: dynamic weights mix
    # -------------------------
    w_trend, a_search = train_w_trend(
        prep_train=prep_train,
        w_def=w_def,
        macro_m_by_decision=m_train,
        mix_strength=float(args.a_mix_strength),
        trials=int(args.a_trials),
        alpha=float(args.a_alpha),
        seed=int(args.seed),
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
    )

    def _mix_weights(decision_dates: List[pd.Timestamp], m_series: pd.Series) -> Dict[pd.Timestamp, Dict[str, float]]:
        out: Dict[pd.Timestamp, Dict[str, float]] = {}
        for d in pd.to_datetime(decision_dates):
            mm0 = float(m_series.get(pd.to_datetime(d), 0.5))
            lam = float(np.clip(float(args.a_mix_strength), 0.0, 1.0))
            mm = float(np.clip(0.5 + lam * (mm0 - 0.5), 0.0, 1.0))
            w_eff = {k: (1.0 - mm) * float(w_def.get(k, 0.0)) + mm * float(w_trend.get(k, 0.0)) for k in w_def.keys()}
            out[pd.to_datetime(d)] = _normalize_weights(w_eff)
        return out

    a_w_train = _mix_weights(prep_train.decision_dates, m_train)
    a_w_test = _mix_weights(prep_test.decision_dates, m_test)

    a_train_eq, a_train_sel, a_train_met, a_train_trades, a_train_turn, _ = simulate_rotation(
        prep=prep_train,
        weights=w_def,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        weights_by_decision=a_w_train,
    )
    a_test_eq, a_test_sel, a_test_met, a_test_trades, a_test_turn, _ = simulate_rotation(
        prep=prep_test,
        weights=w_def,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        weights_by_decision=a_w_test,
    )

    # -------------------------
    # B + A
    # -------------------------
    ba_train_eq, ba_train_sel, ba_train_met, ba_train_trades, ba_train_turn, _ = simulate_rotation(
        prep=prep_train,
        weights=w_def,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        weights_by_decision=a_w_train,
        buffer_by_decision=b_buf_train,
        delta_by_decision=b_del_train,
    )
    ba_test_eq, ba_test_sel, ba_test_met, ba_test_trades, ba_test_turn, _ = simulate_rotation(
        prep=prep_test,
        weights=w_def,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        weights_by_decision=a_w_test,
        buffer_by_decision=b_buf_test,
        delta_by_decision=b_del_test,
    )

    summary_rows = []
    for name, met_train, met_test, tr_train, tr_test, to_train, to_test in [
        ("baseline", base_train_met, base_test_met, base_train_trades, base_test_trades, base_train_turn, base_test_turn),
        ("B_dynamic_params", b_train_met, b_test_met, b_train_trades, b_test_trades, b_train_turn, b_test_turn),
        ("A_mixed_weights", a_train_met, a_test_met, a_train_trades, a_test_trades, a_train_turn, a_test_turn),
        ("B_plus_A", ba_train_met, ba_test_met, ba_train_trades, ba_test_trades, ba_train_turn, ba_test_turn),
    ]:
        summary_rows.append(
            {
                "variant": name,
                "window": "train",
                "cagr": float(met_train.get("cagr", np.nan)),
                "max_drawdown": float(met_train.get("max_drawdown", np.nan)),
                "calmar": float(met_train.get("calmar", np.nan)),
                "max_tuw_days": float(met_train.get("max_tuw_days", np.nan)),
                "recovery_days_from_trough": float(met_train.get("recovery_days_from_trough", np.nan)),
                "trades": int(tr_train),
                "turnover_per_rebalance": float(to_train),
            }
        )
        summary_rows.append(
            {
                "variant": name,
                "window": "test",
                "cagr": float(met_test.get("cagr", np.nan)),
                "max_drawdown": float(met_test.get("max_drawdown", np.nan)),
                "calmar": float(met_test.get("calmar", np.nan)),
                "max_tuw_days": float(met_test.get("max_tuw_days", np.nan)),
                "recovery_days_from_trough": float(met_test.get("recovery_days_from_trough", np.nan)),
                "trades": int(tr_test),
                "turnover_per_rebalance": float(to_test),
            }
        )

    summary = pd.DataFrame(summary_rows)

    # output
    out = str(args.out).strip()
    if not out:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = f"归档_20260106_稳健版/xlsx/trend_liquidity_integration_BA_{ts}.xlsx"

    with pd.ExcelWriter(out, engine="openpyxl") as w:
        pd.DataFrame(
            [
                {
                    "params": str(args.params),
                    "frequency": frequency,
                    "rebalance_timing": rebalance_timing,
                    "pool_size": pool_size,
                    "core_slots": core_slots,
                    "buffer_base": buffer,
                    "score_keep_delta_base": score_keep_delta,
                    "min_hold_rebalances": min_hold_rebalances,
                    "corr_lookback": corr_lookback,
                    "corr_threshold": corr_threshold,
                    "corr_with_core": corr_with_core,
                    "macro_series": str(args.trend_liquidity),
                    "macro_kama": str(args.trend_liquidity_kama),
                    "macro_mode": str(args.macro_mode),
                    "macro_m": (
                        f"m=sigmoid((|tlr_z|+max(0,d20_z))-{shift:.4f})  shift=train_median"
                        if str(args.macro_mode) == "raw_extreme"
                        else f"kama_regime: low_z={float(args.kama_low_z):.2f}, high_z={float(args.kama_high_z):.2f}, slope_days={int(args.kama_slope_days)}"
                    ),
                    "B_buffer_amp": int(args.b_buffer_amp),
                    "B_delta_amp": float(args.b_delta_amp),
                    "B_minhold_amp": int(args.b_minhold_amp),
                    "B_center": float(args.b_center),
                    "A_trials": int(args.a_trials),
                    "A_alpha": float(args.a_alpha),
                    "A_mix_strength": float(args.a_mix_strength),
                    "seed": int(args.seed),
                    "train_window": f"{train_start.date()}..{train_end.date()}",
                    "test_window": f"{test_start.date()}..{test_end.date()}",
                }
            ]
        ).to_excel(w, sheet_name="config", index=False)

        summary.to_excel(w, sheet_name="summary", index=False)

        pd.DataFrame([{"feature": k, "w_def": v, "w_trend": float(w_trend.get(k, 0.0))} for k, v in w_def.items()]).to_excel(
            w, sheet_name="weights_def_trend", index=False
        )

        b_table_train.to_excel(w, sheet_name="B_params_train", index=False)
        b_table_test.to_excel(w, sheet_name="B_params_test", index=False)

        a_search.head(200).to_excel(w, sheet_name="A_search_top200", index=False)

        if macro_table is not None and not macro_table.empty:
            macro_table.reset_index().rename(columns={"index": "date"}).to_excel(w, sheet_name="macro", index=False)

        # equity + selection
        base_train_eq.to_excel(w, sheet_name="baseline_train_eq", index=False)
        base_test_eq.to_excel(w, sheet_name="baseline_test_eq", index=False)
        b_train_eq.to_excel(w, sheet_name="B_train_eq", index=False)
        b_test_eq.to_excel(w, sheet_name="B_test_eq", index=False)
        a_train_eq.to_excel(w, sheet_name="A_train_eq", index=False)
        a_test_eq.to_excel(w, sheet_name="A_test_eq", index=False)
        ba_train_eq.to_excel(w, sheet_name="BA_train_eq", index=False)
        ba_test_eq.to_excel(w, sheet_name="BA_test_eq", index=False)

        base_test_sel.to_excel(w, sheet_name="baseline_test_sel", index=False)
        b_test_sel.to_excel(w, sheet_name="B_test_sel", index=False)
        a_test_sel.to_excel(w, sheet_name="A_test_sel", index=False)
        ba_test_sel.to_excel(w, sheet_name="BA_test_sel", index=False)

    print("\n=== DONE ===")
    print(f"saved: {out}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
