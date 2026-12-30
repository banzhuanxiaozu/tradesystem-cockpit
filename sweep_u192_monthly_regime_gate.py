"""
U192（月度，period_end）轮动：结合“趋势流动性比例×KAMA”市场 Regime 的弱门控优化

目标（按用户当前偏好）：
- 主要目标：提升/维持 Calmar（年化/回撤）
- 次要目标：在不牺牲年化/回撤的前提下，降低 trades（出击次数）

实现方式（可回测、可复现、无未来信息）：
1) 先用固定的 14 因子线性权重打分（横截面分位rank→加权）
2) 用全市场状态变量（趋势流动性比例 + KAMA）构造 regime/m(t)
3) 在不同 regime 下动态调整“粘性参数”（buffer / score_keep_delta / min_hold_rebalances）
4) 可选：在 risk-on（spring/summer）引入“主线弱过滤”
   - 从 daily_market_structure.pkl 读取当日 Top10+100亿 行业
   - 用“指数名称包含行业关键词”做弱过滤（不足则回退，避免硬过滤过度）

输出：
- Excel：baseline + sweep 结果 + 最优方案的净值/选池/动态参数表
- JSON：最优方案参数（便于后续固化到 UI 或 runner）
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import analyze_trend_liquidity_ratio_integration as tl
import optimize_rotation_score as ors
import walk_forward_overfit_check as wf


def _parse_int_list(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def _parse_float_list(s: str) -> List[float]:
    out: List[float] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    return out


def _load_weights_from_params(path: str) -> tuple[Dict[str, float], dict]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    sel = obj.get("selection") or {}
    if not isinstance(sel, dict):
        raise ValueError("params.selection 格式不正确（应为dict）")
    weights = sel.get("weights") or {}
    if not isinstance(weights, dict) or not weights:
        raise ValueError("params.selection.weights 为空或格式不正确")
    weights = {str(k): float(v) for k, v in weights.items()}
    weights = ors.normalize_weights(weights)
    return weights, obj


def _load_universe_and_names(trades_xlsx: str) -> tuple[List[str], Dict[str, str]]:
    df = pd.read_excel(trades_xlsx, usecols=["指数代码", "指数名称"])
    df = df.dropna(subset=["指数代码"]).copy()
    df["code"] = df["指数代码"].map(ors.normalize_index_code)
    df["name"] = df["指数名称"].astype(str)
    df = df[df["code"].astype(str).str.strip().astype(bool)]
    codes = sorted(dict.fromkeys(df["code"].astype(str).tolist()))
    name_map: Dict[str, str] = {}
    for c, g in df.groupby("code"):
        # pick most frequent name
        vc = g["name"].value_counts()
        if not vc.empty:
            name_map[str(c)] = str(vc.index[0])
    return codes, name_map


def _asof_pick_row(df: pd.DataFrame, asof: pd.Timestamp) -> Optional[pd.Series]:
    if df.empty:
        return None
    if "date" in df.columns:
        d = pd.to_datetime(df["date"])
        df2 = df.copy()
        df2["date"] = d
        df2 = df2.sort_values("date")
        pos = int(df2["date"].searchsorted(pd.to_datetime(asof), side="right") - 1)
        if pos < 0:
            return None
        return df2.iloc[pos]
    # fallback: index is datetime
    idx = pd.to_datetime(df.index)
    pos = int(idx.searchsorted(pd.to_datetime(asof), side="right") - 1)
    if pos < 0:
        return None
    return df.iloc[pos]


_ROMAN = re.compile(r"[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+")


def _clean_token(s: str) -> str:
    s = str(s)
    s = _ROMAN.sub("", s)
    s = s.replace(" ", "")
    s = s.replace("（", "(").replace("）", ")")
    # remove bracketed suffixes (often “Ⅱ/收益率”等)
    s = re.sub(r"\(.*?\)", "", s)
    # keep Chinese/letters/numbers
    s = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", s)
    return s.strip()


def _mainline_industries_from_row(row: pd.Series) -> List[str]:
    """
    取当日“Top10+100亿”的行业集合。
    daily_market_structure.pkl 的列 industry_top10_liquidity_start_dates 形如：{行业: 起始日期 or '/'}
    """
    d = row.get("industry_top10_liquidity_start_dates", {})
    if not isinstance(d, dict) or not d:
        return []
    out = []
    for k, v in d.items():
        if v is None:
            continue
        if str(v).strip() == "/":
            continue
        out.append(str(k))
    return out


def _mainline_code_set(
    *,
    industries: Iterable[str],
    code_to_name: Dict[str, str],
    always_allow: Iterable[str],
) -> set[str]:
    tokens = [_clean_token(x) for x in industries]
    tokens = [t for t in tokens if t and len(t) >= 2]
    if not tokens:
        return set([str(c) for c in always_allow if str(c)])

    allow = set([str(c) for c in always_allow if str(c)])
    for code, name in code_to_name.items():
        n = _clean_token(name)
        if not n:
            continue
        if any(t in n for t in tokens):
            allow.add(str(code))
    return allow


def _index_regime(indicators: Dict[str, pd.DataFrame], asof: pd.Timestamp, code: str) -> str:
    """
    用一个宽基指数的“趋势/风险偏好”做门控（低自由度）：
    - risk_on: close > MA120 且 mom20>0
    - risk_off: close < MA120 且 mom20<0
    - 其余: transition
    """
    code = str(code)
    if not code.strip():
        return "transition"
    if code not in indicators or indicators[code].empty:
        return "transition"
    df = indicators[code]
    d = ors.last_available(df, pd.to_datetime(asof))
    if d is None:
        return "transition"
    close = float(pd.to_numeric(df.loc[d, "close"], errors="coerce")) if "close" in df.columns else np.nan
    # MA120: prefer existing MA120; fallback to rolling mean
    if "MA120" in df.columns:
        ma120 = float(pd.to_numeric(df.loc[d, "MA120"], errors="coerce"))
    else:
        s = pd.to_numeric(df.loc[:d, "close"], errors="coerce").dropna()
        ma120 = float(s.rolling(120, min_periods=60).mean().iloc[-1]) if len(s) >= 60 else np.nan
    # mom20
    s2 = pd.to_numeric(df.loc[:d, "close"], errors="coerce").dropna()
    mom20 = float(s2.pct_change(20).iloc[-1]) if len(s2) >= 21 else np.nan

    if np.isfinite(close) and np.isfinite(ma120) and np.isfinite(mom20):
        if close > ma120 and mom20 > 0:
            return "risk_on"
        if close < ma120 and mom20 < 0:
            return "risk_off"
    return "transition"


def _hs300_regime(indicators: Dict[str, pd.DataFrame], asof: pd.Timestamp) -> str:
    return _index_regime(indicators, asof, code="000300")


def _merge_eligibility(
    *,
    base: Dict[pd.Timestamp, set[str]],
    extra: Dict[pd.Timestamp, set[str]],
    min_needed: int,
) -> Dict[pd.Timestamp, set[str]]:
    if not base:
        return extra
    out: Dict[pd.Timestamp, set[str]] = {}
    for d, s in extra.items():
        s2 = set(s)
        b = base.get(pd.to_datetime(d))
        if b:
            inter = set(b).intersection(s2)
            out[pd.to_datetime(d)] = inter if len(inter) >= int(min_needed) else s2
        else:
            out[pd.to_datetime(d)] = s2
    return out


def _apply_mainline_soft_filter(
    *,
    eligible: Dict[pd.Timestamp, set[str]],
    allow_by_decision: Dict[pd.Timestamp, set[str]],
    active_regimes: set[str],
    regime_by_decision: Dict[pd.Timestamp, str],
    min_needed: int,
) -> Dict[pd.Timestamp, set[str]]:
    out: Dict[pd.Timestamp, set[str]] = {}
    for d, s in eligible.items():
        d = pd.to_datetime(d)
        reg = str(regime_by_decision.get(d, "neutral"))
        allow = allow_by_decision.get(d, set())
        if reg in active_regimes and allow:
            inter = set(s).intersection(set(allow))
            out[d] = inter if len(inter) >= int(min_needed) else set(s)
        else:
            out[d] = set(s)
    return out


def _simulate(
    *,
    prep: wf.WindowPrep,
    weights: Dict[str, float],
    eligible_by_decision: Dict[pd.Timestamp, set[str]],
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer_base: int,
    delta_base: float,
    min_hold_base: int,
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
        buffer=int(buffer_base),
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        ranked_by_rebalance=prep.ranked_by_decision,
        corr_by_rebalance=prep.corr_by_decision,
        eligible_by_rebalance=eligible_by_decision,
        core_codes=[],
        core_slots=int(core_slots),
        corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(delta_base),
        min_hold_rebalances=int(min_hold_base),
        buffer_by_rebalance=buffer_by_decision,
        score_keep_delta_by_rebalance=delta_by_decision,
        min_hold_rebalances_by_rebalance=min_hold_by_decision,
    )


def _metric(m: Dict[str, float], k: str) -> float:
    return float(m.get(k, np.nan))


@dataclass(frozen=True)
class WindowResult:
    cagr: float
    max_drawdown: float
    calmar: float
    trades: int
    turnover: float
    max_trades_per_year: int


def _to_window_result(met: Dict[str, float], trades: int, turnover: float, trades_by_year: pd.Series) -> WindowResult:
    max_trades_year = 0
    if trades_by_year is not None and not trades_by_year.empty:
        v = pd.to_numeric(trades_by_year, errors="coerce").dropna()
        if not v.empty:
            max_trades_year = int(v.max())
    return WindowResult(
        cagr=float(met.get("cagr", np.nan)),
        max_drawdown=float(met.get("max_drawdown", np.nan)),
        calmar=float(met.get("calmar", np.nan)),
        trades=int(trades),
        turnover=float(turnover),
        max_trades_per_year=int(max_trades_year),
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-params", required=True, help="基准参数JSON（含 weights + selection）")
    p.add_argument("--trades", default="交易明细_20260103_211114_clean_ohlc.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")

    p.add_argument("--market-structure", default="总量策略/data/market_structure/daily_market_structure.pkl")
    p.add_argument("--trend-liquidity", default="总量策略/data/market_indicators/trend_liquidity_ratio_latest.pkl")
    p.add_argument("--trend-liquidity-kama", default="总量策略/data/market_indicators/trend_liquidity_ratio_kama_latest.pkl")

    p.add_argument("--train-start", default="2016-01-01")
    p.add_argument("--train-end", default="2021-12-31")
    p.add_argument("--val-start", default="2022-01-01")
    p.add_argument("--val-end", default="2023-12-31")
    p.add_argument("--test-start", default="2024-01-01")
    p.add_argument("--test-end", default="2025-12-31")

    # kama_regime thresholds
    p.add_argument("--kama-low-z", type=float, default=-0.8)
    p.add_argument("--kama-high-z", type=float, default=0.8)
    p.add_argument("--kama-slope-days", type=int, default=20)
    p.add_argument("--use-hs300-filter", action="store_true", help="若 HS300 风险Off，则下调 m（更保守）")

    # dynamic mapping sweep
    p.add_argument("--centers", default="0.5")
    p.add_argument("--buffer-amps", default="0,4,8,12")
    p.add_argument("--delta-amps", default="0,0.05,0.1")
    p.add_argument("--minhold-amps", default="0,1,2,3")

    # candidate pool method (override base-params.selection.candidate_pool.method)
    p.add_argument(
        "--candidate-method",
        default="",
        choices=["", "effectiveness_rank", "hybrid_eff_mom", "effectiveness"],
        help="候选池方法（空=沿用base-params）",
    )
    p.add_argument("--candidate-w-eff", default="", help="hybrid_eff_mom 的 w_eff 列表（逗号分隔）；空=沿用base-params.w_eff")

    # objective & absolute constraints
    p.add_argument(
        "--objective",
        default="robust_calmar",
        choices=["robust_calmar", "val_cagr", "robust_cagr"],
        help="排序目标：robust_calmar=min(train,val)；val_cagr=最大化验证窗年化；robust_cagr=min(train,val)",
    )
    p.add_argument("--max-dd", type=float, default=0.0, help="最大回撤约束（0=不启用；0.15表示MaxDD>=-15%）")
    p.add_argument("--max-trades-per-year", type=int, default=0, help="每年交易次数上限（按买入日，0=不启用）")

    # feasibility constraints (vs baseline rotation, on train/val)
    p.add_argument("--cagr-drop-train", type=float, default=0.02, help="训练窗CAGR允许低于baseline的绝对值（例如0.02=2%）")
    p.add_argument("--cagr-drop-val", type=float, default=0.01, help="验证窗CAGR允许低于baseline的绝对值")
    p.add_argument("--dd-worse-train", type=float, default=0.05, help="训练窗回撤允许比baseline更差的幅度（绝对值）")
    p.add_argument("--dd-worse-val", type=float, default=0.03, help="验证窗回撤允许比baseline更差的幅度（绝对值）")

    p.add_argument("--mainline-filter", action="store_true", help="启用主线弱过滤（仅 spring/summer 生效）")
    p.add_argument("--mainline-active", default="spring,summer", help="哪些regime启用主线过滤")

    p.add_argument("--top-report", type=int, default=10, help="导出TopN方案（含test结果）")
    p.add_argument("--out-xlsx", default="")
    p.add_argument("--out-params", default="")
    args = p.parse_args()

    weights, base_obj = _load_weights_from_params(str(args.base_params))
    sel = base_obj.get("selection") or {}

    pool_size = int(base_obj.get("pool_size", 4))
    core_slots = int(sel.get("core_slots", 3))
    corr_with_core = bool(sel.get("corr_with_core", True))
    corr_lookback = int(sel.get("corr_lookback", 120))
    corr_threshold = float(sel.get("corr_threshold", 0.95))

    buffer_base = int(sel.get("buffer", 6))
    delta_base = float(sel.get("score_keep_delta", 0.0))
    min_hold_base = int(sel.get("min_hold_rebalances", 2))

    smooth_window = int(sel.get("smooth_window", 20))
    poshold_source = str(sel.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel.get("position_hold_threshold", 50.0))
    strat = sel.get("strategy_features", {}) if isinstance(sel.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 1095))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    # candidate pool config (effectiveness_rank TopK)
    cp = sel.get("candidate_pool", {}) if isinstance(sel.get("candidate_pool", {}), dict) else {}
    cand_topk = int(cp.get("pool_size", 50))
    cand_min_trades = int(cp.get("min_trades", 10))
    eff_w = cp.get("effectiveness_rank_weights", {}) if isinstance(cp.get("effectiveness_rank_weights", {}), dict) else {}
    cand_w_mean = float(eff_w.get("str_mean", 0.4))
    cand_w_tstat = float(eff_w.get("str_tstat", 0.3))
    cand_w_win = float(eff_w.get("str_win", 0.2))
    cand_w_n = float(eff_w.get("str_n", 0.1))
    cand_max_stale = int(cp.get("max_stale_days", 10))
    cand_min_close_obs = int(cp.get("min_close_obs", 252))
    cand_min_expect = float(cp.get("min_expect", 0.007))
    cand_min_tstat = float(cp.get("min_tstat", 2.0))
    cand_method_base = str(cp.get("method", "effectiveness_rank")).strip() or "effectiveness_rank"
    cand_method = str(args.candidate_method).strip() or cand_method_base
    cand_w_eff_base = float(cp.get("w_eff", 0.65))
    cand_w_eff_list = _parse_float_list(str(args.candidate_w_eff)) if str(args.candidate_w_eff).strip() else []
    if cand_method == "hybrid_eff_mom":
        w_eff_list = cand_w_eff_list or [float(cand_w_eff_base)]
        bad = [x for x in w_eff_list if not (0.0 <= float(x) <= 1.0)]
        if bad:
            raise ValueError(f"candidate_w_eff 必须在[0,1]：{bad}")
    else:
        w_eff_list = [float(cand_w_eff_base)]

    universe, code_to_name = _load_universe_and_names(str(args.trades))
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
    val_start = pd.to_datetime(args.val_start)
    val_end = pd.to_datetime(args.val_end)
    test_start = pd.to_datetime(args.test_start)
    test_end = pd.to_datetime(args.test_end)

    def _prep(start: pd.Timestamp, end: pd.Timestamp) -> wf.WindowPrep:
        return wf.prepare_window(
            trades_all_global=trades_all_global,
            indicators=indicators,
            universe=universe,
            start_cut=start,
            end_cut=end,
            frequency="monthly",
            rebalance_timing="period_end",
            corr_lookback=corr_lookback,
            smooth_window=smooth_window,
            str_lookback_days=str_lookback_days,
            str_shrink_k=str_shrink_k,
            str_min_trades=str_min_trades,
            elig_min_trades=elig_min_trades,
        )

    prep_train = _prep(train_start, train_end)
    prep_val = _prep(val_start, val_end)
    prep_test = _prep(test_start, test_end)
    min_needed = int(pool_size)

    def _build_candidate_eligibility(prep: wf.WindowPrep, method: str, w_eff: float) -> Dict[pd.Timestamp, set[str]]:
        method = str(method).strip() or "effectiveness_rank"
        if method == "hybrid_eff_mom":
            return ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
                indicators=prep.indicators,
                ranked_by_rebalance=prep.ranked_by_decision,
                universe=prep.universe,
                topk=int(cand_topk),
                w_eff=float(w_eff),
                eff_w_mean=float(cand_w_mean),
                eff_w_tstat=float(cand_w_tstat),
                eff_w_win=float(cand_w_win),
                eff_w_n=float(cand_w_n),
                min_trades=int(cand_min_trades),
                max_stale_days=int(cand_max_stale),
                min_close_obs=int(cand_min_close_obs),
            )
        if method == "effectiveness":
            return ors.build_effectiveness_topk_eligibility_by_rebalance(
                indicators=prep.indicators,
                strat_feats_by_rebalance=prep.strat_feats_by_decision,
                universe=prep.universe,
                topk=int(cand_topk),
                min_trades=int(cand_min_trades),
                min_expect=float(cand_min_expect),
                min_tstat=float(cand_min_tstat),
                max_stale_days=int(cand_max_stale),
                min_close_obs=int(cand_min_close_obs),
            )
        return ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            strat_feats_by_rebalance=prep.strat_feats_by_decision,
            universe=prep.universe,
            topk=int(cand_topk),
            min_trades=int(cand_min_trades),
            w_mean=float(cand_w_mean),
            w_tstat=float(cand_w_tstat),
            w_win=float(cand_w_win),
            w_n=float(cand_w_n),
            max_stale_days=int(cand_max_stale),
            min_close_obs=int(cand_min_close_obs),
        )

    # macro regime (daily) -> decision_dates
    ratio = tl.load_series(str(args.trend_liquidity))
    kama = tl.load_series(str(args.trend_liquidity_kama))
    m_daily, m_table = tl.build_macro_m_kama_regime(
        ratio=ratio,
        kama=kama,
        low_z=float(args.kama_low_z),
        high_z=float(args.kama_high_z),
        slope_days=int(args.kama_slope_days),
    )

    def _asof_align_obj(series: pd.Series, dates: List[pd.Timestamp]) -> pd.Series:
        s = series.sort_index()
        idx = s.index.values
        vals = s.values
        dt = pd.to_datetime(pd.Index(dates)).values.astype("datetime64[ns]")
        pos = np.searchsorted(idx, dt, side="right") - 1
        out = np.full(len(dt), None, dtype=object)
        ok = pos >= 0
        out[ok] = vals[pos[ok]]
        return pd.Series(out, index=pd.to_datetime(dates))

    def _build_m_and_regime(prep: wf.WindowPrep) -> tuple[pd.Series, Dict[pd.Timestamp, str], Dict[pd.Timestamp, str]]:
        m = tl.asof_align(m_daily, prep.decision_dates)
        reg_s = _asof_align_obj(m_table.set_index(m_table.index)["regime"], prep.decision_dates)
        reg_map = {pd.to_datetime(d): str(reg_s.loc[pd.to_datetime(d)]) for d in reg_s.index}
        hs_map = {pd.to_datetime(d): _hs300_regime(prep.indicators, pd.to_datetime(d)) for d in prep.decision_dates}
        if bool(args.use_hs300_filter):
            # 简单门控：HS300 risk_off 时，把 m 拉低（更保守）
            for d in m.index:
                if hs_map.get(pd.to_datetime(d)) == "risk_off":
                    m.loc[pd.to_datetime(d)] = min(float(m.loc[pd.to_datetime(d)]), 0.30)
                    reg_map[pd.to_datetime(d)] = "winter"
        return m.astype(float), reg_map, hs_map

    m_train, reg_train, hs_train = _build_m_and_regime(prep_train)
    m_val, reg_val, hs_val = _build_m_and_regime(prep_val)
    m_test, reg_test, hs_test = _build_m_and_regime(prep_test)

    # mainline allow set by decision_date
    ms_df = pd.read_pickle(str(args.market_structure))
    always_allow = ["000300", "000905", "000852", "399673", "399317"]
    allow_train: Dict[pd.Timestamp, set[str]] = {}
    allow_val: Dict[pd.Timestamp, set[str]] = {}
    allow_test: Dict[pd.Timestamp, set[str]] = {}

    def _build_allow(prep: wf.WindowPrep) -> Dict[pd.Timestamp, set[str]]:
        out: Dict[pd.Timestamp, set[str]] = {}
        for d in prep.decision_dates:
            row = _asof_pick_row(ms_df, pd.to_datetime(d))
            inds = _mainline_industries_from_row(row) if row is not None else []
            out[pd.to_datetime(d)] = _mainline_code_set(industries=inds, code_to_name=code_to_name, always_allow=always_allow)
        return out

    if bool(args.mainline_filter):
        allow_train = _build_allow(prep_train)
        allow_val = _build_allow(prep_val)
        allow_test = _build_allow(prep_test)

    active_regimes = set([r.strip() for r in str(args.mainline_active).split(",") if r.strip()])

    centers = _parse_float_list(str(args.centers))
    buffer_amps = _parse_int_list(str(args.buffer_amps))
    delta_amps = _parse_float_list(str(args.delta_amps))
    minhold_amps = _parse_int_list(str(args.minhold_amps))
    def _variant_key(method: str, w_eff: float) -> Tuple[str, float]:
        return (str(method).strip() or "effectiveness_rank", float(round(float(w_eff), 6)))

    elig_cache: Dict[Tuple[str, float], Dict[str, Dict[pd.Timestamp, set[str]]]] = {}
    baseline_summary: Dict[Tuple[str, float], Dict[str, WindowResult]] = {}
    baseline_curves: Dict[Tuple[str, float], Dict[str, pd.DataFrame]] = {}
    baseline_rows: List[dict] = []

    rows: List[dict] = []

    for w_eff in w_eff_list:
        vkey = _variant_key(cand_method, float(w_eff))

        cand_train = _build_candidate_eligibility(prep_train, cand_method, float(w_eff))
        cand_val = _build_candidate_eligibility(prep_val, cand_method, float(w_eff))
        cand_test = _build_candidate_eligibility(prep_test, cand_method, float(w_eff))

        elig_train = _merge_eligibility(base=prep_train.eligible_by_decision, extra=cand_train, min_needed=min_needed)
        elig_val = _merge_eligibility(base=prep_val.eligible_by_decision, extra=cand_val, min_needed=min_needed)
        elig_test = _merge_eligibility(base=prep_test.eligible_by_decision, extra=cand_test, min_needed=min_needed)

        if bool(args.mainline_filter):
            elig_train_main = _apply_mainline_soft_filter(
                eligible=elig_train,
                allow_by_decision=allow_train,
                active_regimes=active_regimes,
                regime_by_decision=reg_train,
                min_needed=min_needed,
            )
            elig_val_main = _apply_mainline_soft_filter(
                eligible=elig_val,
                allow_by_decision=allow_val,
                active_regimes=active_regimes,
                regime_by_decision=reg_val,
                min_needed=min_needed,
            )
            elig_test_main = _apply_mainline_soft_filter(
                eligible=elig_test,
                allow_by_decision=allow_test,
                active_regimes=active_regimes,
                regime_by_decision=reg_test,
                min_needed=min_needed,
            )
        else:
            elig_train_main, elig_val_main, elig_test_main = elig_train, elig_val, elig_test

        elig_cache[vkey] = {"train": elig_train_main, "val": elig_val_main, "test": elig_test_main}

        # baseline rotation（同一候选池/主线过滤，仅关闭动态粘性参数）
        base_train_eq, base_train_sel, base_train_met, base_train_trades, base_train_turn, base_train_by_year = _simulate(
            prep=prep_train,
            weights=weights,
            eligible_by_decision=elig_train_main,
            pool_size=pool_size,
            core_slots=core_slots,
            corr_with_core=corr_with_core,
            corr_lookback=corr_lookback,
            corr_threshold=corr_threshold,
            buffer_base=buffer_base,
            delta_base=delta_base,
            min_hold_base=min_hold_base,
        )
        base_val_eq, base_val_sel, base_val_met, base_val_trades, base_val_turn, base_val_by_year = _simulate(
            prep=prep_val,
            weights=weights,
            eligible_by_decision=elig_val_main,
            pool_size=pool_size,
            core_slots=core_slots,
            corr_with_core=corr_with_core,
            corr_lookback=corr_lookback,
            corr_threshold=corr_threshold,
            buffer_base=buffer_base,
            delta_base=delta_base,
            min_hold_base=min_hold_base,
        )
        base_test_eq, base_test_sel, base_test_met, base_test_trades, base_test_turn, base_test_by_year = _simulate(
            prep=prep_test,
            weights=weights,
            eligible_by_decision=elig_test_main,
            pool_size=pool_size,
            core_slots=core_slots,
            corr_with_core=corr_with_core,
            corr_lookback=corr_lookback,
            corr_threshold=corr_threshold,
            buffer_base=buffer_base,
            delta_base=delta_base,
            min_hold_base=min_hold_base,
        )

        base_train = _to_window_result(base_train_met, base_train_trades, base_train_turn, base_train_by_year)
        base_val = _to_window_result(base_val_met, base_val_trades, base_val_turn, base_val_by_year)
        base_test = _to_window_result(base_test_met, base_test_trades, base_test_turn, base_test_by_year)

        baseline_summary[vkey] = {"train": base_train, "val": base_val, "test": base_test}
        baseline_curves[vkey] = {
            "train_eq": base_train_eq,
            "val_eq": base_val_eq,
            "test_eq": base_test_eq,
            "train_sel": base_train_sel,
            "val_sel": base_val_sel,
            "test_sel": base_test_sel,
        }
        for w, r in [("train", base_train), ("val", base_val), ("test", base_test)]:
            baseline_rows.append({"candidate_method": vkey[0], "candidate_w_eff": vkey[1], "window": w, **r.__dict__})

        # sweep dynamic mapping
        for center in centers:
            for b_amp in buffer_amps:
                for d_amp in delta_amps:
                    for mh_amp in minhold_amps:
                        bbuf_tr, bdel_tr, bmh_tr, _ = tl.build_dynamic_params(
                            prep_train.decision_dates,
                            m_train,
                            base_buffer=buffer_base,
                            base_delta=delta_base,
                            buffer_amp=int(b_amp),
                            delta_amp=float(d_amp),
                            center=float(center),
                            base_min_hold=min_hold_base,
                            min_hold_amp=int(mh_amp),
                        )
                        bbuf_val, bdel_val, bmh_val, _ = tl.build_dynamic_params(
                            prep_val.decision_dates,
                            m_val,
                            base_buffer=buffer_base,
                            base_delta=delta_base,
                            buffer_amp=int(b_amp),
                            delta_amp=float(d_amp),
                            center=float(center),
                            base_min_hold=min_hold_base,
                            min_hold_amp=int(mh_amp),
                        )

                        # train eval
                        _, _, tr_met, tr_trades, tr_turn, tr_by_year = _simulate(
                            prep=prep_train,
                            weights=weights,
                            eligible_by_decision=elig_train_main,
                            pool_size=pool_size,
                            core_slots=core_slots,
                            corr_with_core=corr_with_core,
                            corr_lookback=corr_lookback,
                            corr_threshold=corr_threshold,
                            buffer_base=buffer_base,
                            delta_base=delta_base,
                            min_hold_base=min_hold_base,
                            buffer_by_decision=bbuf_tr,
                            delta_by_decision=bdel_tr,
                            min_hold_by_decision=bmh_tr,
                        )
                        tr = _to_window_result(tr_met, tr_trades, tr_turn, tr_by_year)

                        # feasibility vs baseline (train)
                        if np.isfinite(base_train.cagr) and np.isfinite(tr.cagr):
                            if tr.cagr < base_train.cagr - float(args.cagr_drop_train):
                                continue
                        if np.isfinite(base_train.max_drawdown) and np.isfinite(tr.max_drawdown):
                            if tr.max_drawdown < base_train.max_drawdown - float(args.dd_worse_train):
                                continue

                        # absolute constraints
                        if float(args.max_dd) > 0:
                            if np.isfinite(tr.max_drawdown) and tr.max_drawdown < -float(args.max_dd):
                                continue
                        if int(args.max_trades_per_year) > 0:
                            if int(tr.max_trades_per_year) > int(args.max_trades_per_year):
                                continue

                        # val eval
                        _, _, va_met, va_trades, va_turn, va_by_year = _simulate(
                            prep=prep_val,
                            weights=weights,
                            eligible_by_decision=elig_val_main,
                            pool_size=pool_size,
                            core_slots=core_slots,
                            corr_with_core=corr_with_core,
                            corr_lookback=corr_lookback,
                            corr_threshold=corr_threshold,
                            buffer_base=buffer_base,
                            delta_base=delta_base,
                            min_hold_base=min_hold_base,
                            buffer_by_decision=bbuf_val,
                            delta_by_decision=bdel_val,
                            min_hold_by_decision=bmh_val,
                        )
                        va = _to_window_result(va_met, va_trades, va_turn, va_by_year)

                        if np.isfinite(base_val.cagr) and np.isfinite(va.cagr):
                            if va.cagr < base_val.cagr - float(args.cagr_drop_val):
                                continue
                        if np.isfinite(base_val.max_drawdown) and np.isfinite(va.max_drawdown):
                            if va.max_drawdown < base_val.max_drawdown - float(args.dd_worse_val):
                                continue

                        if float(args.max_dd) > 0:
                            if np.isfinite(va.max_drawdown) and va.max_drawdown < -float(args.max_dd):
                                continue
                        if int(args.max_trades_per_year) > 0:
                            if int(va.max_trades_per_year) > int(args.max_trades_per_year):
                                continue

                        robust_calmar = (
                            float(min(tr.calmar, va.calmar)) if np.isfinite(tr.calmar) and np.isfinite(va.calmar) else np.nan
                        )
                        robust_cagr = float(min(tr.cagr, va.cagr)) if np.isfinite(tr.cagr) and np.isfinite(va.cagr) else np.nan

                        rows.append(
                            {
                                "candidate_method": vkey[0],
                                "candidate_w_eff": vkey[1],
                                "center": float(center),
                                "buffer_amp": int(b_amp),
                                "delta_amp": float(d_amp),
                                "minhold_amp": int(mh_amp),
                                "train_cagr": tr.cagr,
                                "train_dd": tr.max_drawdown,
                                "train_calmar": tr.calmar,
                                "train_trades": tr.trades,
                                "train_max_trades_per_year": tr.max_trades_per_year,
                                "train_turnover": tr.turnover,
                                "val_cagr": va.cagr,
                                "val_dd": va.max_drawdown,
                                "val_calmar": va.calmar,
                                "val_trades": va.trades,
                                "val_max_trades_per_year": va.max_trades_per_year,
                                "val_turnover": va.turnover,
                                "robust_cagr": robust_cagr,
                                "robust_calmar": robust_calmar,
                            }
                        )

    sweep = pd.DataFrame(rows)
    if sweep.empty:
        raise RuntimeError("无可行方案（约束过严或 sweep 范围过窄）")

    objective = str(args.objective).strip() or "robust_calmar"
    if objective == "val_cagr":
        sort_cols = ["val_cagr", "val_calmar", "robust_calmar", "val_max_trades_per_year", "val_trades", "val_turnover"]
        ascending = [False, False, False, True, True, True]
    elif objective == "robust_cagr":
        sort_cols = ["robust_cagr", "robust_calmar", "val_calmar", "val_max_trades_per_year", "val_trades", "val_turnover"]
        ascending = [False, False, False, True, True, True]
    else:
        sort_cols = ["robust_calmar", "val_calmar", "robust_cagr", "val_max_trades_per_year", "val_trades", "val_turnover"]
        ascending = [False, False, False, True, True, True]

    sweep = sweep.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)

    top_n = int(max(1, int(args.top_report)))
    top = sweep.head(top_n).copy()

    best_row = sweep.iloc[0].to_dict()
    best_candidate_method = str(best_row.get("candidate_method", "")).strip() or "effectiveness_rank"
    best_candidate_w_eff = float(best_row.get("candidate_w_eff", cand_w_eff_base))
    best_key = _variant_key(best_candidate_method, best_candidate_w_eff)
    if best_key not in baseline_summary:
        raise RuntimeError(f"内部错误：找不到 best_key={best_key} 的 baseline_summary")

    # run test for topN
    test_rows: List[dict] = []
    best_details: Optional[dict] = None
    best_sheets: Dict[str, pd.DataFrame] = {}

    for i, row in top.iterrows():
        cand_method_row = str(row.get("candidate_method", "")).strip() or "effectiveness_rank"
        cand_w_eff_row = float(row.get("candidate_w_eff", cand_w_eff_base))
        vkey_row = _variant_key(cand_method_row, cand_w_eff_row)
        elig_test_main = elig_cache.get(vkey_row, {}).get("test")
        if elig_test_main is None:
            raise RuntimeError(f"内部错误：找不到 {vkey_row} 的 test eligibility")

        center = float(row["center"])
        b_amp = int(row["buffer_amp"])
        d_amp = float(row["delta_amp"])
        mh_amp = int(row["minhold_amp"])

        bbuf_test, bdel_test, bmh_test, dyn_test = tl.build_dynamic_params(
            prep_test.decision_dates,
            m_test,
            base_buffer=buffer_base,
            base_delta=delta_base,
            buffer_amp=int(b_amp),
            delta_amp=float(d_amp),
            center=float(center),
            base_min_hold=min_hold_base,
            min_hold_amp=int(mh_amp),
        )

        te_eq, te_sel, te_met, te_trades, te_turn, te_by_year = _simulate(
            prep=prep_test,
            weights=weights,
            eligible_by_decision=elig_test_main,
            pool_size=pool_size,
            core_slots=core_slots,
            corr_with_core=corr_with_core,
            corr_lookback=corr_lookback,
            corr_threshold=corr_threshold,
            buffer_base=buffer_base,
            delta_base=delta_base,
            min_hold_base=min_hold_base,
            buffer_by_decision=bbuf_test,
            delta_by_decision=bdel_test,
            min_hold_by_decision=bmh_test,
        )
        te = _to_window_result(te_met, te_trades, te_turn, te_by_year)

        test_rows.append(
            {
                "rank": int(i + 1),
                "candidate_method": cand_method_row,
                "candidate_w_eff": float(cand_w_eff_row),
                "center": center,
                "buffer_amp": b_amp,
                "delta_amp": d_amp,
                "minhold_amp": mh_amp,
                "test_cagr": te.cagr,
                "test_dd": te.max_drawdown,
                "test_calmar": te.calmar,
                "test_trades": te.trades,
                "test_max_trades_per_year": te.max_trades_per_year,
                "test_turnover": te.turnover,
            }
        )

        if best_details is None:
            best_details = {
                "center": center,
                "buffer_amp": b_amp,
                "delta_amp": d_amp,
                "minhold_amp": mh_amp,
            }
            # enrich dyn table
            dyn_test2 = dyn_test.copy()
            dyn_test2["candidate_method"] = cand_method_row
            dyn_test2["candidate_w_eff"] = float(cand_w_eff_row)
            dyn_test2["regime"] = dyn_test2["decision_date"].map(lambda d: reg_test.get(pd.to_datetime(d), "neutral"))
            dyn_test2["hs300"] = dyn_test2["decision_date"].map(lambda d: hs_test.get(pd.to_datetime(d), "transition"))
            if bool(args.mainline_filter):
                dyn_test2["mainline_n"] = dyn_test2["decision_date"].map(lambda d: len(allow_test.get(pd.to_datetime(d), set())))
            best_sheets = {
                "best_test_equity": te_eq,
                "best_test_sel": te_sel,
                "best_dynamic_params_test": dyn_test2,
            }

    test_df = pd.DataFrame(test_rows)

    # baseline for best variant
    base_train = baseline_summary[best_key]["train"]
    base_val = baseline_summary[best_key]["val"]
    base_test = baseline_summary[best_key]["test"]
    base_train_eq = baseline_curves[best_key]["train_eq"]
    base_val_eq = baseline_curves[best_key]["val_eq"]
    base_test_eq = baseline_curves[best_key]["test_eq"]
    base_train_sel = baseline_curves[best_key]["train_sel"]
    base_val_sel = baseline_curves[best_key]["val_sel"]
    base_test_sel = baseline_curves[best_key]["test_sel"]
    baseline_all_df = pd.DataFrame(baseline_rows)

    # outputs
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_xlsx = str(args.out_xlsx).strip() or f"归档_20260106_稳健版/xlsx/sweep_u192_monthly_regimeGate_{ts}.xlsx"
    out_params = str(args.out_params).strip() or f"归档_20260106_稳健版/params/u192_monthly_regimeGate_{ts}.json"

    cfg = pd.DataFrame(
        [
            {"base_params": str(args.base_params), "trades": str(args.trades), "processed_dir": str(args.processed_dir)},
            {"train": f"{train_start.date()}..{train_end.date()}", "val": f"{val_start.date()}..{val_end.date()}", "test": f"{test_start.date()}..{test_end.date()}"},
            {"kama_low_z": float(args.kama_low_z), "kama_high_z": float(args.kama_high_z), "kama_slope_days": int(args.kama_slope_days), "use_hs300_filter": bool(args.use_hs300_filter)},
            {"mainline_filter": bool(args.mainline_filter), "mainline_active": str(args.mainline_active), "market_structure": str(args.market_structure)},
            {
                "candidate_method_base": str(cand_method_base),
                "candidate_method_used": str(best_candidate_method),
                "candidate_w_eff_base": float(cand_w_eff_base),
                "candidate_w_eff_best": float(best_candidate_w_eff),
                "candidate_w_eff_list": ",".join([str(float(x)) for x in w_eff_list]),
            },
            {
                "cand_topk": int(cand_topk),
                "cand_min_trades": int(cand_min_trades),
                "cand_min_expect": float(cand_min_expect),
                "cand_min_tstat": float(cand_min_tstat),
                "cand_max_stale": int(cand_max_stale),
                "cand_min_close_obs": int(cand_min_close_obs),
            },
            {"objective": str(objective), "max_dd": float(args.max_dd), "max_trades_per_year": int(args.max_trades_per_year)},
            {"buffer_base": buffer_base, "delta_base": delta_base, "min_hold_base": min_hold_base, "centers": str(args.centers), "buffer_amps": str(args.buffer_amps), "delta_amps": str(args.delta_amps), "minhold_amps": str(args.minhold_amps)},
            {"cagr_drop_train": float(args.cagr_drop_train), "cagr_drop_val": float(args.cagr_drop_val), "dd_worse_train": float(args.dd_worse_train), "dd_worse_val": float(args.dd_worse_val)},
            {"best_center": float(best_row.get("center", 0.5)), "best_buffer_amp": int(best_row.get("buffer_amp", 0)), "best_delta_amp": float(best_row.get("delta_amp", 0.0)), "best_minhold_amp": int(best_row.get("minhold_amp", 0))},
        ]
    )

    baseline_df = pd.DataFrame(
        [
            {"window": "train", **base_train.__dict__},
            {"window": "val", **base_val.__dict__},
            {"window": "test", **base_test.__dict__},
        ]
    )

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        cfg.to_excel(writer, sheet_name="config", index=False)
        pd.DataFrame({"code": universe, "name": [code_to_name.get(c, "") for c in universe]}).to_excel(writer, sheet_name="universe", index=False)
        baseline_df.to_excel(writer, sheet_name="baseline_rotation", index=False)
        baseline_all_df.to_excel(writer, sheet_name="baseline_by_candidate", index=False)
        sweep.to_excel(writer, sheet_name="sweep", index=False)
        top.to_excel(writer, sheet_name="top_train_val", index=False)
        test_df.to_excel(writer, sheet_name="top_with_test", index=False)
        _weights = pd.DataFrame([{"feature": f, "weight": float(weights.get(f, 0.0))} for f in ors.FEATURES])
        _weights.to_excel(writer, sheet_name="weights", index=False)

        # baseline curves
        base_train_eq.to_excel(writer, sheet_name="baseline_train_eq", index=False)
        base_val_eq.to_excel(writer, sheet_name="baseline_val_eq", index=False)
        base_test_eq.to_excel(writer, sheet_name="baseline_test_eq", index=False)
        base_train_sel.to_excel(writer, sheet_name="baseline_train_sel", index=False)
        base_val_sel.to_excel(writer, sheet_name="baseline_val_sel", index=False)
        base_test_sel.to_excel(writer, sheet_name="baseline_test_sel", index=False)

        # best details
        for k, df in best_sheets.items():
            df.to_excel(writer, sheet_name=k[:31], index=False)

    params_obj = {
        "name": "U192月度-宏观Regime门控-粘性参数动态",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "base_params": str(args.base_params),
        "trades": str(args.trades),
        "processed_dir": str(args.processed_dir),
        "market_structure": str(args.market_structure),
        "trend_liquidity": str(args.trend_liquidity),
        "trend_liquidity_kama": str(args.trend_liquidity_kama),
        "windows": {
            "train": f"{train_start.date()}..{train_end.date()}",
            "val": f"{val_start.date()}..{val_end.date()}",
            "test": f"{test_start.date()}..{test_end.date()}",
        },
        "kama_regime": {
            "low_z": float(args.kama_low_z),
            "high_z": float(args.kama_high_z),
            "slope_days": int(args.kama_slope_days),
            "use_hs300_filter": bool(args.use_hs300_filter),
        },
        "candidate_pool": {
            "method": str(best_candidate_method),
            "w_eff": float(best_candidate_w_eff),
            "pool_size": int(cand_topk),
            "min_trades": int(cand_min_trades),
            "min_expect": float(cand_min_expect),
            "min_tstat": float(cand_min_tstat),
            "max_stale_days": int(cand_max_stale),
            "min_close_obs": int(cand_min_close_obs),
            "effectiveness_rank_weights": {"str_mean": float(cand_w_mean), "str_tstat": float(cand_w_tstat), "str_win": float(cand_w_win), "str_n": float(cand_w_n)},
        },
        "mainline_filter": {"enabled": bool(args.mainline_filter), "active_regimes": list(active_regimes)},
        "dynamic_mapping": best_details or {},
        "objective": str(objective),
        "constraints": {
            "max_dd": float(args.max_dd),
            "max_trades_per_year": int(args.max_trades_per_year),
            "cagr_drop_train": float(args.cagr_drop_train),
            "cagr_drop_val": float(args.cagr_drop_val),
            "dd_worse_train": float(args.dd_worse_train),
            "dd_worse_val": float(args.dd_worse_val),
        },
        "selection": {
            "pool_size": int(pool_size),
            "core_slots": int(core_slots),
            "corr_lookback": int(corr_lookback),
            "corr_threshold": float(corr_threshold),
            "corr_with_core": bool(corr_with_core),
            "buffer_base": int(buffer_base),
            "score_keep_delta_base": float(delta_base),
            "min_hold_base": int(min_hold_base),
        },
        "weights": {k: float(weights.get(k, 0.0)) for k in ors.FEATURES},
        "report_xlsx": str(out_xlsx),
        "baseline_rotation": {"train": base_train.__dict__, "val": base_val.__dict__, "test": base_test.__dict__},
    }
    Path(out_params).write_text(json.dumps(params_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"OK -> {out_xlsx}")
    print(f"OK -> {out_params}")
    print("baseline_rotation:")
    print(baseline_df.to_string(index=False))
    print("best_dynamic_mapping:", best_details)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
