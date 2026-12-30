"""
导出 U192（月度，period_end）轮动策略的对比评估报告（含“趋势流动性比例×KAMA”宏观门控与主线弱过滤）

用途：
- baseline：base-params 原始策略（不启用宏观门控、不启用主线弱过滤）
- candidate：在 baseline 基础上叠加：
  1) 宏观门控（趋势流动性比例 + KAMA）→ m(t)/regime
  2) 可选 HS300 风险门控：risk_off → 强制 winter（更保守）
  3) 可选主线弱过滤：仅在指定 regime（默认 spring/summer）对候选池做“行业主线”弱过滤
  4) 可选动态粘性参数：buffer / score_keep_delta / min_hold_rebalances 随 m(t) 动态变化

输出 Excel（便于“打开excel”直接看）：
- summary：核心指标对比（CAGR/MaxDD/Calmar/trades/turnover + 月/季胜率）
- config：参数与数据路径
- equity_*：净值曲线
- sel_*：每次调仓的选池（core/satellite/selected）
- dynamic_params：每次调仓的 m/regime/HS300 + 动态粘性参数
- monthly/quarterly/yearly：与沪深300对比的分期收益与胜率
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import analyze_trend_liquidity_ratio_integration as tl
import optimize_rotation_score as ors
import walk_forward_overfit_check as wf
from sweep_u192_monthly_regime_gate import (
    _apply_mainline_soft_filter,
    _asof_pick_row,
    _clean_token,
    _hs300_regime,
    _load_universe_and_names,
    _mainline_code_set,
    _mainline_industries_from_row,
    _merge_eligibility,
)


def _asof_align_obj(series: pd.Series, dates: List[pd.Timestamp], default: str = "neutral") -> pd.Series:
    """对齐 object Series 到 dates：取 <=date 的最后可用值。"""
    if series.empty:
        return pd.Series([default] * len(dates), index=pd.to_datetime(dates), dtype=object)
    s = series.sort_index()
    idx = s.index.values
    vals = s.values
    dt = pd.to_datetime(pd.Index(dates)).values.astype("datetime64[ns]")
    pos = np.searchsorted(idx, dt, side="right") - 1
    out = np.full(len(dt), default, dtype=object)
    ok = pos >= 0
    out[ok] = vals[pos[ok]]
    return pd.Series(out, index=pd.to_datetime(dates), dtype=object)


@dataclass(frozen=True)
class CandidateConfig:
    use_hs300_filter: bool
    mainline_filter: bool
    mainline_active: List[str]
    mainline_bonus: float
    mainline_bonus_method: str
    mainline_exposure_cache_dir: str
    mainline_exposure_max_stale_days: int
    mainline_bonus_active: List[str]
    stage_early_age_max: int
    stage_late_age_min: int
    stage_mid_weight: float
    stage_late_weight: float
    stage_dynamic_enabled: bool
    stage_dynamic_center: float
    stage_dynamic_buffer_amp: int
    stage_dynamic_delta_amp: float
    stage_dynamic_minhold_amp: int
    stage_dynamic_core_slots_amp: int
    stage_dynamic_corr_threshold_amp: float
    overheat_penalty: float
    overheat_crowding_bad_th: float
    overheat_mom_th: float
    overheat_amt_th: float
    overheat_risk_off_mul: float
    overheat_risk_on_mul: float
    overheat_neutral_mul: float
    throttle_core_slots_by_hs300: Dict[str, int]
    throttle_corr_threshold_by_hs300: Dict[str, float]
    candidate_method: str
    candidate_w_eff: float
    center: float
    buffer_amp: int
    delta_amp: float
    minhold_amp: int
    kama_low_z: float
    kama_high_z: float
    kama_slope_days: int


def _load_base_params(base_params_path: str) -> tuple[Dict[str, float], dict]:
    obj = json.loads(Path(base_params_path).read_text(encoding="utf-8"))
    sel = obj.get("selection") or {}
    if not isinstance(sel, dict):
        raise ValueError("base-params.selection 格式不正确")
    weights = sel.get("weights") or {}
    if not isinstance(weights, dict) or not weights:
        raise ValueError("base-params.selection.weights 为空或格式不正确")
    weights = ors.normalize_weights({str(k): float(v) for k, v in weights.items()})
    return weights, obj


def _load_candidate_config(args: argparse.Namespace) -> CandidateConfig:
    if str(args.config_json).strip():
        obj = json.loads(Path(str(args.config_json)).read_text(encoding="utf-8"))
        kama = obj.get("kama_regime") or {}
        mainline = obj.get("mainline_filter") or {}
        mainline_bonus = obj.get("mainline_bonus") or {}
        exposure = obj.get("index_exposure") or {}
        stage = obj.get("market_structure_stage") or {}
        stage_dyn = obj.get("stage_dynamic_mapping") or {}
        overheat = obj.get("overheat_penalty") or {}
        throttle = obj.get("throttle_mapping") or {}
        dyn = obj.get("dynamic_mapping") or {}
        cand = obj.get("candidate_pool") or {}
        method = str(mainline_bonus.get("method", "")).strip().lower() if isinstance(mainline_bonus, dict) else ""
        if not method:
            method = str(exposure.get("method", "")).strip().lower() if isinstance(exposure, dict) else ""
        if method not in {"", "name", "exposure", "stage"}:
            method = "name"
        cache_dir = ""
        if isinstance(exposure, dict):
            cache_dir = str(exposure.get("cache_dir", "")).strip()
        if not cache_dir:
            cache_dir = str(getattr(args, "index_exposure_cache_dir", "")).strip()
        max_stale = None
        if isinstance(exposure, dict) and exposure.get("max_stale_days", None) is not None:
            max_stale = exposure.get("max_stale_days", None)
        stage_early_age_max = int(stage.get("early_age_max", getattr(args, "stage_early_age_max", 20)))
        stage_late_age_min = int(stage.get("late_age_min", getattr(args, "stage_late_age_min", 120)))
        stage_mid_weight = float(stage.get("mid_weight", getattr(args, "stage_mid_weight", 0.3)))
        stage_late_weight = float(stage.get("late_weight", getattr(args, "stage_late_weight", 0.0)))
        stage_dyn_enabled = bool(stage_dyn.get("enabled", getattr(args, "stage_dynamic_enabled", False)))
        stage_dyn_center = float(stage_dyn.get("center", getattr(args, "stage_dynamic_center", 0.5)))
        stage_dyn_buffer_amp = int(stage_dyn.get("buffer_amp", getattr(args, "stage_dynamic_buffer_amp", 0)))
        stage_dyn_delta_amp = float(stage_dyn.get("delta_amp", getattr(args, "stage_dynamic_delta_amp", 0.0)))
        stage_dyn_minhold_amp = int(stage_dyn.get("minhold_amp", getattr(args, "stage_dynamic_minhold_amp", 0)))
        stage_dyn_core_amp = int(stage_dyn.get("core_slots_amp", getattr(args, "stage_dynamic_core_slots_amp", 0)))
        stage_dyn_corr_amp = float(stage_dyn.get("corr_threshold_amp", getattr(args, "stage_dynamic_corr_threshold_amp", 0.0)))
        return CandidateConfig(
            use_hs300_filter=bool(kama.get("use_hs300_filter", False)),
            mainline_filter=bool(mainline.get("enabled", False)),
            mainline_active=[str(x) for x in (mainline.get("active_regimes") or []) if str(x).strip()] or ["spring", "summer"],
            mainline_bonus=float(mainline_bonus.get("bonus", 0.0)) if bool(mainline_bonus.get("enabled", False)) else 0.0,
            mainline_bonus_method=str(method or "name"),
            mainline_exposure_cache_dir=str(cache_dir or "总量策略/data/cache/index_industry_exposure_u192"),
            mainline_exposure_max_stale_days=int(max_stale) if max_stale is not None else int(getattr(args, "index_exposure_max_stale_days", 120)),
            mainline_bonus_active=[
                str(x) for x in (mainline_bonus.get("active_regimes") or []) if str(x).strip()
            ]
            or ["spring", "summer"],
            stage_early_age_max=int(stage_early_age_max),
            stage_late_age_min=int(stage_late_age_min),
            stage_mid_weight=float(stage_mid_weight),
            stage_late_weight=float(stage_late_weight),
            stage_dynamic_enabled=bool(stage_dyn_enabled),
            stage_dynamic_center=float(stage_dyn_center),
            stage_dynamic_buffer_amp=int(stage_dyn_buffer_amp),
            stage_dynamic_delta_amp=float(stage_dyn_delta_amp),
            stage_dynamic_minhold_amp=int(stage_dyn_minhold_amp),
            stage_dynamic_core_slots_amp=int(stage_dyn_core_amp),
            stage_dynamic_corr_threshold_amp=float(stage_dyn_corr_amp),
            overheat_penalty=float(overheat.get("penalty", 0.0)) if bool(overheat.get("enabled", False)) else 0.0,
            overheat_crowding_bad_th=float(overheat.get("crowding_bad_th", 0.9)),
            overheat_mom_th=float(overheat.get("mom_th", 0.8)),
            overheat_amt_th=float(overheat.get("amt_th", 0.8)),
            overheat_risk_off_mul=float(overheat.get("risk_off_mul", 1.5)),
            overheat_risk_on_mul=float(overheat.get("risk_on_mul", 0.8)),
            overheat_neutral_mul=float(overheat.get("neutral_mul", 1.0)),
            throttle_core_slots_by_hs300={
                str(k): int(v) for k, v in (throttle.get("core_slots_by_hs300", {}) or {}).items() if str(k).strip()
            },
            throttle_corr_threshold_by_hs300={
                str(k): float(v)
                for k, v in (throttle.get("corr_threshold_by_hs300", {}) or {}).items()
                if str(k).strip()
            },
            candidate_method=str(cand.get("method", "")).strip(),
            candidate_w_eff=float(cand.get("w_eff", 0.65)),
            center=float(dyn.get("center", 0.5)),
            buffer_amp=int(dyn.get("buffer_amp", 0)),
            delta_amp=float(dyn.get("delta_amp", 0.0)),
            minhold_amp=int(dyn.get("minhold_amp", 0)),
            kama_low_z=float(kama.get("low_z", -0.8)),
            kama_high_z=float(kama.get("high_z", 0.8)),
            kama_slope_days=int(kama.get("slope_days", 20)),
        )

    return CandidateConfig(
        use_hs300_filter=bool(args.use_hs300_filter),
        mainline_filter=bool(args.mainline_filter),
        mainline_active=[x.strip() for x in str(args.mainline_active).split(",") if x.strip()] or ["spring", "summer"],
        mainline_bonus=float(getattr(args, "mainline_bonus", 0.0) or 0.0),
        mainline_bonus_method=str(getattr(args, "mainline_bonus_method", "name") or "name").strip().lower(),
        mainline_exposure_cache_dir=str(getattr(args, "index_exposure_cache_dir", "")).strip() or "总量策略/data/cache/index_industry_exposure_u192",
        mainline_exposure_max_stale_days=int(getattr(args, "index_exposure_max_stale_days", 120)),
        mainline_bonus_active=[x.strip() for x in str(getattr(args, "mainline_bonus_active", "")).split(",") if x.strip()]
        or ["spring", "summer"],
        stage_early_age_max=int(getattr(args, "stage_early_age_max", 20)),
        stage_late_age_min=int(getattr(args, "stage_late_age_min", 120)),
        stage_mid_weight=float(getattr(args, "stage_mid_weight", 0.3)),
        stage_late_weight=float(getattr(args, "stage_late_weight", 0.0)),
        stage_dynamic_enabled=bool(getattr(args, "stage_dynamic_enabled", False)),
        stage_dynamic_center=float(getattr(args, "stage_dynamic_center", 0.5)),
        stage_dynamic_buffer_amp=int(getattr(args, "stage_dynamic_buffer_amp", 0)),
        stage_dynamic_delta_amp=float(getattr(args, "stage_dynamic_delta_amp", 0.0)),
        stage_dynamic_minhold_amp=int(getattr(args, "stage_dynamic_minhold_amp", 0)),
        stage_dynamic_core_slots_amp=int(getattr(args, "stage_dynamic_core_slots_amp", 0)),
        stage_dynamic_corr_threshold_amp=float(getattr(args, "stage_dynamic_corr_threshold_amp", 0.0)),
        overheat_penalty=float(getattr(args, "overheat_penalty", 0.0) or 0.0),
        overheat_crowding_bad_th=float(getattr(args, "overheat_crowding_bad_th", 0.9)),
        overheat_mom_th=float(getattr(args, "overheat_mom_th", 0.8)),
        overheat_amt_th=float(getattr(args, "overheat_amt_th", 0.8)),
        overheat_risk_off_mul=float(getattr(args, "overheat_risk_off_mul", 1.5)),
        overheat_risk_on_mul=float(getattr(args, "overheat_risk_on_mul", 0.8)),
        overheat_neutral_mul=float(getattr(args, "overheat_neutral_mul", 1.0)),
        throttle_core_slots_by_hs300={},
        throttle_corr_threshold_by_hs300={},
        candidate_method=str(args.candidate_method).strip() if str(args.candidate_method).strip() else "",
        candidate_w_eff=float(args.candidate_w_eff) if args.candidate_w_eff is not None else 0.65,
        center=float(args.dynamic_center),
        buffer_amp=int(args.dynamic_buffer_amp),
        delta_amp=float(args.dynamic_delta_amp),
        minhold_amp=int(args.dynamic_minhold_amp),
        kama_low_z=float(args.kama_low_z),
        kama_high_z=float(args.kama_high_z),
        kama_slope_days=int(args.kama_slope_days),
    )


def _period_returns(equity: pd.Series, bench: pd.Series, freq: str) -> pd.DataFrame:
    """
    freq: pandas offset alias, e.g. 'ME'|'QE'|'YE'
    """
    equity = equity.sort_index()
    bench = bench.sort_index().reindex(equity.index).ffill()
    eq_end = equity.resample(freq).last()
    bn_end = bench.resample(freq).last()
    eq_ret = eq_end.pct_change().dropna()
    bn_ret = bn_end.pct_change().dropna()
    eq_ret, bn_ret = eq_ret.align(bn_ret, join="inner")
    out = pd.DataFrame({"strategy": eq_ret.astype(float), "hs300": bn_ret.astype(float)})
    out["diff"] = out["strategy"] - out["hs300"]
    out["win"] = out["strategy"] > out["hs300"]
    return out


def _build_allow_by_decision(
    *,
    market_structure_df: pd.DataFrame,
    decision_dates: List[pd.Timestamp],
    code_to_name: Dict[str, str],
    always_allow: Iterable[str],
) -> Dict[pd.Timestamp, set[str]]:
    out: Dict[pd.Timestamp, set[str]] = {}
    for d in decision_dates:
        row = _asof_pick_row(market_structure_df, pd.to_datetime(d))
        inds = _mainline_industries_from_row(row) if row is not None else []
        out[pd.to_datetime(d)] = _mainline_code_set(industries=inds, code_to_name=code_to_name, always_allow=always_allow)
    return out


def _build_mainline_strength_by_decision(
    *,
    market_structure_df: pd.DataFrame,
    decision_dates: List[pd.Timestamp],
    code_to_name: Dict[str, str],
) -> Dict[pd.Timestamp, Dict[str, float]]:
    """
    主线“软偏置”：返回每个决策日的 {code: strength(0~1)}。
    strength 使用当日 industry_amounts（趋势口径成交额）在 Top10 主线行业内的相对排名衰减。
    """
    out: Dict[pd.Timestamp, Dict[str, float]] = {}
    if market_structure_df is None or market_structure_df.empty:
        for d in decision_dates:
            out[pd.to_datetime(d)] = {}
        return out

    for d in decision_dates:
        d = pd.to_datetime(d)
        row = _asof_pick_row(market_structure_df, d)
        if row is None:
            out[d] = {}
            continue

        inds = _mainline_industries_from_row(row)
        if not inds:
            out[d] = {}
            continue

        amounts = row.get("industry_amounts", {})
        pairs: List[Tuple[str, float]] = []
        if isinstance(amounts, dict) and amounts:
            for ind in inds:
                try:
                    v = float(amounts.get(ind, np.nan))
                except Exception:
                    v = np.nan
                if np.isfinite(v):
                    pairs.append((str(ind), float(v)))
        if pairs:
            pairs.sort(key=lambda x: x[1], reverse=True)
            ordered_inds = [p[0] for p in pairs]
        else:
            ordered_inds = [str(x) for x in inds]

        n = len(ordered_inds)
        weights_by_token: Dict[str, float] = {}
        for i, ind in enumerate(ordered_inds):
            tok = _clean_token(ind)
            if not tok:
                continue
            w = float((n - i) / n) if n > 0 else 0.0
            weights_by_token[tok] = max(weights_by_token.get(tok, 0.0), w)

        strength: Dict[str, float] = {}
        for code, name in code_to_name.items():
            n2 = _clean_token(name)
            if not n2:
                continue
            best = 0.0
            for tok, w in weights_by_token.items():
                if tok and tok in n2:
                    best = max(best, float(w))
            if best > 0:
                strength[str(code)] = float(best)
        out[d] = strength

    return out


def _build_mainline_industry_strength_by_decision(
    *,
    market_structure_df: pd.DataFrame,
    decision_dates: List[pd.Timestamp],
) -> Dict[pd.Timestamp, Dict[str, float]]:
    """
    返回每个决策日的 {industry: strength(0~1)}。
    strength 使用当日 industry_amounts（趋势口径成交额）在 Top10 主线行业内的相对排名衰减。
    """
    out: Dict[pd.Timestamp, Dict[str, float]] = {}
    if market_structure_df is None or market_structure_df.empty:
        for d in decision_dates:
            out[pd.to_datetime(d)] = {}
        return out

    for d in decision_dates:
        d = pd.to_datetime(d)
        row = _asof_pick_row(market_structure_df, d)
        if row is None:
            out[d] = {}
            continue

        inds = _mainline_industries_from_row(row)
        if not inds:
            out[d] = {}
            continue

        amounts = row.get("industry_amounts", {})
        pairs: List[Tuple[str, float]] = []
        if isinstance(amounts, dict) and amounts:
            for ind in inds:
                try:
                    v = float(amounts.get(ind, np.nan))
                except Exception:
                    v = np.nan
                if np.isfinite(v):
                    pairs.append((str(ind), float(v)))
        if pairs:
            pairs.sort(key=lambda x: x[1], reverse=True)
            ordered_inds = [p[0] for p in pairs]
        else:
            ordered_inds = [str(x) for x in inds]

        n = len(ordered_inds)
        strength: Dict[str, float] = {}
        for i, ind in enumerate(ordered_inds):
            if not str(ind).strip():
                continue
            w = float((n - i) / n) if n > 0 else 0.0
            if np.isfinite(w) and w > 0:
                strength[str(ind)] = float(w)
        out[d] = strength

    return out


def _build_exposure_alignment_by_decision(
    *,
    industry_strength_by_decision: Dict[pd.Timestamp, Dict[str, float]],
    decision_dates: List[pd.Timestamp],
    universe: List[str],
    exposure_cache_dir: str,
    max_stale_days: int,
) -> Dict[pd.Timestamp, Dict[str, float]]:
    """
    基于指数成分股行业暴露的对齐得分（通用函数）：
    返回每个决策日的 {code: alignment}。
    """
    exposure_dir = Path(str(exposure_cache_dir))
    out: Dict[pd.Timestamp, Dict[str, float]] = {pd.to_datetime(d): {} for d in decision_dates}
    if not exposure_dir.exists():
        return out

    # cache exposures per code (lazy load)
    exposure_cache: Dict[str, pd.DataFrame] = {}
    td_cache: Dict[str, np.ndarray] = {}

    def _load(code: str) -> Optional[pd.DataFrame]:
        key = str(code).strip().upper()
        if not key:
            return None
        if key in exposure_cache:
            return exposure_cache[key]
        p = exposure_dir / f"{key}.parquet"
        if not p.exists():
            exposure_cache[key] = pd.DataFrame(columns=["trade_date", "industry", "weight"])
            td_cache[key] = np.array([], dtype=np.int64)
            return exposure_cache[key]
        df = pd.read_parquet(p)
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            exposure_cache[key] = pd.DataFrame(columns=["trade_date", "industry", "weight"])
            td_cache[key] = np.array([], dtype=np.int64)
            return exposure_cache[key]
        for col in ["trade_date", "industry", "weight"]:
            if col not in df.columns:
                exposure_cache[key] = pd.DataFrame(columns=["trade_date", "industry", "weight"])
                td_cache[key] = np.array([], dtype=np.int64)
                return exposure_cache[key]
        df2 = df[["trade_date", "industry", "weight"]].copy()
        df2["trade_date"] = pd.to_numeric(df2["trade_date"], errors="coerce").astype("Int64")
        df2 = df2.dropna(subset=["trade_date", "industry", "weight"]).copy()
        df2["industry"] = df2["industry"].astype(str)
        df2["weight"] = pd.to_numeric(df2["weight"], errors="coerce").astype(float)
        df2 = df2[np.isfinite(df2["weight"])].copy()
        if df2.empty:
            exposure_cache[key] = pd.DataFrame(columns=["trade_date", "industry", "weight"])
            td_cache[key] = np.array([], dtype=np.int64)
            return exposure_cache[key]
        df2["trade_date"] = df2["trade_date"].astype(int)
        df2 = df2.sort_values("trade_date")
        exposure_cache[key] = df2
        td_cache[key] = np.array(sorted(df2["trade_date"].unique().tolist()), dtype=np.int64)
        return exposure_cache[key]

    def _yyyymmdd(d: pd.Timestamp) -> int:
        d = pd.to_datetime(d)
        return int(d.strftime("%Y%m%d"))

    max_stale = int(max(0, int(max_stale_days)))

    for d in decision_dates:
        d = pd.to_datetime(d)
        strength = industry_strength_by_decision.get(d, {})
        if not strength:
            continue
        d_int = _yyyymmdd(d)

        for code in universe:
            code_u = str(code).strip().upper()
            if not code_u:
                continue
            df = _load(code_u)
            if df is None or df.empty:
                continue
            tds = td_cache.get(code_u, np.array([], dtype=np.int64))
            if tds.size == 0:
                continue
            pos = int(np.searchsorted(tds, d_int, side="right") - 1)
            if pos < 0:
                continue
            snap = int(tds[pos])
            if max_stale > 0:
                snap_dt = pd.to_datetime(str(snap), format="%Y%m%d", errors="coerce")
                if pd.notna(snap_dt):
                    st = int((d.normalize() - pd.to_datetime(snap_dt).normalize()).days)
                    if st > max_stale:
                        continue

            g = df[df["trade_date"] == snap]
            if g.empty:
                continue
            tot = float(g["weight"].sum())
            if not np.isfinite(tot) or tot <= 0:
                continue
            # normalize weights to sum=1.0 (robust against tiny mapping loss)
            w_norm = g["weight"].astype(float) / tot
            # dot with strength (strength can be negative for "stage" method)
            align = 0.0
            for ind, w in zip(g["industry"].astype(str).tolist(), w_norm.tolist()):
                s = float(strength.get(str(ind), 0.0) or 0.0)
                if not np.isfinite(s) or not np.isfinite(float(w)):
                    continue
                align += float(w) * s
            if np.isfinite(align) and float(align) != 0.0:
                out[d][code_u] = float(np.clip(float(align), -1.0, 1.0))

    return out


def _build_mainline_strength_by_decision_exposure(
    *,
    market_structure_df: pd.DataFrame,
    decision_dates: List[pd.Timestamp],
    universe: List[str],
    exposure_cache_dir: str,
    max_stale_days: int,
) -> Dict[pd.Timestamp, Dict[str, float]]:
    ind_strength_by_dec = _build_mainline_industry_strength_by_decision(
        market_structure_df=market_structure_df,
        decision_dates=decision_dates,
    )
    return _build_exposure_alignment_by_decision(
        industry_strength_by_decision=ind_strength_by_dec,
        decision_dates=decision_dates,
        universe=universe,
        exposure_cache_dir=exposure_cache_dir,
        max_stale_days=max_stale_days,
    )


def _build_market_structure_stage_by_decision(
    *,
    market_structure_df: pd.DataFrame,
    decision_dates: List[pd.Timestamp],
    early_age_max: int,
    late_age_min: int,
    mid_weight: float,
    late_weight: float,
) -> tuple[Dict[pd.Timestamp, Dict[str, float]], pd.DataFrame, pd.Series]:
    """
    构造“主线阶段/变化”行业强度（用于更贴近主观交易：偏好新进Top10与早期主线）。

    - early: 新进Top10 或 (age<=early_age_max)
    - late:  age>=late_age_min
    - mid:   介于两者之间

    每个决策日返回:
    - industry_strength_by_decision: {date: {industry: strength}}  (可为负，取决于 late_weight)
    - stage_table: decision_date + new/turnover/age 等诊断
    - stage_m: 每期“早期主线占比” (0..1)
    """
    out: Dict[pd.Timestamp, Dict[str, float]] = {}
    rows = []
    stage_m_vals = {}

    if market_structure_df is None or market_structure_df.empty:
        for d in decision_dates:
            out[pd.to_datetime(d)] = {}
            stage_m_vals[pd.to_datetime(d)] = np.nan
        return out, pd.DataFrame(), pd.Series(stage_m_vals)

    prev_top: set[str] = set()
    early_age_max = int(max(0, int(early_age_max)))
    late_age_min = int(max(0, int(late_age_min)))
    mid_weight = float(mid_weight)
    late_weight = float(late_weight)

    for d in decision_dates:
        d = pd.to_datetime(d)
        row = _asof_pick_row(market_structure_df, d)
        if row is None:
            out[d] = {}
            stage_m_vals[d] = np.nan
            rows.append(
                {
                    "decision_date": d,
                    "top_n": 0,
                    "new_n": 0,
                    "turnover": np.nan,
                    "early_n": 0,
                    "early_ratio": np.nan,
                    "avg_age": np.nan,
                    "med_age": np.nan,
                    "max_age": np.nan,
                }
            )
            continue

        top_inds = [str(x) for x in _mainline_industries_from_row(row)]
        top_set = set(top_inds)
        new_set = set(top_set - prev_top) if prev_top else set(top_set)
        union = top_set | prev_top
        inter = top_set & prev_top
        turnover = float(1.0 - (len(inter) / len(union))) if union else np.nan

        start_dates = row.get("industry_top10_liquidity_start_dates", {})
        ages = []
        age_by_ind: Dict[str, float] = {}
        if isinstance(start_dates, dict):
            for ind in top_inds:
                v = start_dates.get(ind)
                if v is None or str(v).strip() == "/":
                    continue
                dt = pd.to_datetime(str(v), errors="coerce")
                if pd.isna(dt):
                    continue
                age = float((d.normalize() - dt.normalize()).days)
                if np.isfinite(age):
                    age_by_ind[str(ind)] = age
                    ages.append(age)

        # base strength by amount rank (0..1)
        amounts = row.get("industry_amounts", {})
        pairs: List[Tuple[str, float]] = []
        if isinstance(amounts, dict) and amounts:
            for ind in top_inds:
                try:
                    v = float(amounts.get(ind, np.nan))
                except Exception:
                    v = np.nan
                if np.isfinite(v):
                    pairs.append((str(ind), float(v)))
        if pairs:
            pairs.sort(key=lambda x: x[1], reverse=True)
            ordered = [p[0] for p in pairs]
        else:
            ordered = list(top_inds)
        n = len(ordered)
        base_strength: Dict[str, float] = {}
        for i, ind in enumerate(ordered):
            if not str(ind).strip():
                continue
            w = float((n - i) / n) if n > 0 else 0.0
            if np.isfinite(w) and w > 0:
                base_strength[str(ind)] = float(w)

        # stage multiplier
        early_n = 0
        strength: Dict[str, float] = {}
        for ind in top_inds:
            b = float(base_strength.get(ind, 0.0) or 0.0)
            if b <= 0 or not np.isfinite(b):
                continue
            age = age_by_ind.get(ind, np.nan)
            is_new = ind in new_set
            is_early = bool(is_new) or (np.isfinite(age) and early_age_max > 0 and age <= float(early_age_max))
            is_late = bool(np.isfinite(age) and late_age_min > 0 and age >= float(late_age_min))
            if is_early:
                mult = 1.0
                early_n += 1
            elif is_late:
                mult = float(late_weight)
            else:
                mult = float(mid_weight)
            s = float(b) * float(mult)
            if np.isfinite(s) and s != 0.0:
                strength[str(ind)] = float(s)

        top_n = len(top_inds)
        early_ratio = float(early_n / top_n) if top_n > 0 else np.nan
        stage_m_vals[d] = early_ratio
        out[d] = strength
        rows.append(
            {
                "decision_date": d,
                "top_n": int(top_n),
                "new_n": int(len(new_set)),
                "turnover": turnover,
                "early_n": int(early_n),
                "early_ratio": early_ratio,
                "avg_age": float(np.nanmean(ages)) if ages else np.nan,
                "med_age": float(np.nanmedian(ages)) if ages else np.nan,
                "max_age": float(np.nanmax(ages)) if ages else np.nan,
            }
        )
        prev_top = set(top_set)

    stage_table = pd.DataFrame(rows).sort_values("decision_date").reset_index(drop=True)
    stage_m = pd.Series(stage_m_vals).sort_index()
    return out, stage_table, stage_m


def _combine_dynamic_maps(
    *,
    decision_dates: List[pd.Timestamp],
    base_value: float,
    macro_map: Optional[Dict[pd.Timestamp, float]],
    stage_map: Optional[Dict[pd.Timestamp, float]],
    clamp_min: float,
    clamp_max: Optional[float] = None,
) -> Dict[pd.Timestamp, float]:
    out: Dict[pd.Timestamp, float] = {}
    for d in decision_dates:
        d = pd.to_datetime(d)
        v0 = float(macro_map.get(d, base_value)) if macro_map is not None else float(base_value)
        v1 = float(stage_map.get(d, base_value)) if stage_map is not None else float(base_value)
        v = float(v0) + (float(v1) - float(base_value))
        if np.isfinite(clamp_min):
            v = float(max(float(clamp_min), v))
        if clamp_max is not None and np.isfinite(float(clamp_max)):
            v = float(min(float(clamp_max), v))
        out[d] = float(v)
    return out


def _build_overheat_adjust_by_decision(
    *,
    ranked_by_decision: Dict[pd.Timestamp, pd.DataFrame],
    decision_dates: List[pd.Timestamp],
    hs300_by_decision: Dict[pd.Timestamp, str],
    regime_by_decision: Dict[pd.Timestamp, str],
    crowding_bad_th: float,
    mom_th: float,
    amt_th: float,
    penalty: float,
    risk_off_mul: float,
    risk_on_mul: float,
    neutral_mul: float,
) -> Dict[pd.Timestamp, Dict[str, float]]:
    """
    拥挤/过热惩罚（软因子）：对满足“拥挤+放量+短动量高”的指数，给一个负向 score 调整项。
    这里使用横截面rank（0~1）来做阈值，避免不同指标量纲问题。
    """
    out: Dict[pd.Timestamp, Dict[str, float]] = {}
    if float(penalty) <= 0:
        for d in decision_dates:
            out[pd.to_datetime(d)] = {}
        return out

    crowd_th = float(np.clip(float(crowding_bad_th), 0.0, 1.0))
    mom_th = float(np.clip(float(mom_th), 0.0, 1.0))
    amt_th = float(np.clip(float(amt_th), 0.0, 1.0))

    for d in decision_dates:
        d = pd.to_datetime(d)
        ranked = ranked_by_decision.get(d)
        if ranked is None or ranked.empty:
            out[d] = {}
            continue

        hs = str(hs300_by_decision.get(d, "transition"))
        reg = str(regime_by_decision.get(d, "neutral"))

        mul = float(neutral_mul)
        if hs == "risk_off" or reg in {"autumn", "winter"}:
            mul = float(risk_off_mul)
        elif reg in {"spring", "summer"} and hs != "risk_off":
            mul = float(risk_on_mul)

        pen = float(-abs(float(penalty)) * mul)

        if not {"crowding", "mom20", "amt_ratio"}.issubset(set(ranked.columns)):
            out[d] = {}
            continue
        crowd_good = pd.to_numeric(ranked["crowding"], errors="coerce")
        mom_rank = pd.to_numeric(ranked["mom20"], errors="coerce")
        amt_rank = pd.to_numeric(ranked["amt_ratio"], errors="coerce")

        crowd_bad = 1.0 - crowd_good
        flag = (crowd_bad >= crowd_th) & (mom_rank >= mom_th) & (amt_rank >= amt_th)
        flag = flag.fillna(False)
        codes = flag[flag].index.astype(str).tolist()
        out[d] = {str(code): pen for code in codes}

    return out


def _build_candidate_env(
    *,
    prep: wf.WindowPrep,
    code_to_name: Dict[str, str],
    cfg: CandidateConfig,
    market_structure_path: str,
    trend_liquidity_path: str,
    trend_liquidity_kama_path: str,
    pool_size: int,
) -> tuple[pd.Series, Dict[pd.Timestamp, str], Dict[pd.Timestamp, str], Dict[pd.Timestamp, set[str]], pd.DataFrame]:
    ratio = tl.load_series(trend_liquidity_path)
    kama = tl.load_series(trend_liquidity_kama_path)
    m_daily, table = tl.build_macro_m_kama_regime(
        ratio=ratio,
        kama=kama,
        low_z=float(cfg.kama_low_z),
        high_z=float(cfg.kama_high_z),
        slope_days=int(cfg.kama_slope_days),
    )
    m = tl.asof_align(m_daily, prep.decision_dates).astype(float)

    reg_daily = table["regime"].astype(str)
    reg_s = _asof_align_obj(reg_daily, prep.decision_dates, default="neutral")
    reg_map: Dict[pd.Timestamp, str] = {pd.to_datetime(d): str(reg_s.loc[pd.to_datetime(d)]) for d in reg_s.index}

    hs_map: Dict[pd.Timestamp, str] = {pd.to_datetime(d): _hs300_regime(prep.indicators, pd.to_datetime(d)) for d in prep.decision_dates}

    if bool(cfg.use_hs300_filter):
        for d in m.index:
            if hs_map.get(pd.to_datetime(d)) == "risk_off":
                m.loc[pd.to_datetime(d)] = min(float(m.loc[pd.to_datetime(d)]), 0.30)
                reg_map[pd.to_datetime(d)] = "winter"

    allow_by_decision: Dict[pd.Timestamp, set[str]] = {}
    if bool(cfg.mainline_filter):
        ms_df = pd.read_pickle(market_structure_path)
        allow_by_decision = _build_allow_by_decision(
            market_structure_df=ms_df,
            decision_dates=prep.decision_dates,
            code_to_name=code_to_name,
            always_allow=["000300", "000905", "000852", "399673", "399317"],
        )

    # dynamic params table (for export)
    bbuf, bdel, bmh, dyn = tl.build_dynamic_params(
        prep.decision_dates,
        m,
        base_buffer=0,  # placeholders, overwritten by caller for export convenience
        base_delta=0.0,
        buffer_amp=int(cfg.buffer_amp),
        delta_amp=float(cfg.delta_amp),
        center=float(cfg.center),
        base_min_hold=0,
        min_hold_amp=int(cfg.minhold_amp),
    )
    dyn2 = dyn.copy()
    dyn2["regime"] = dyn2["decision_date"].map(lambda d: reg_map.get(pd.to_datetime(d), "neutral"))
    dyn2["hs300"] = dyn2["decision_date"].map(lambda d: hs_map.get(pd.to_datetime(d), "transition"))
    if bool(cfg.mainline_filter):
        dyn2["mainline_n"] = dyn2["decision_date"].map(lambda d: len(allow_by_decision.get(pd.to_datetime(d), set())))
    else:
        dyn2["mainline_n"] = 0

    # dyn table above uses placeholders; caller will rebuild actual maps with base_* later.
    return m, reg_map, hs_map, allow_by_decision, dyn2


def _simulate_once(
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
    core_slots_by_decision: Optional[Dict[pd.Timestamp, int]] = None,
    corr_threshold_by_decision: Optional[Dict[pd.Timestamp, float]] = None,
    score_adjust_by_decision: Optional[Dict[pd.Timestamp, Dict[str, float]]] = None,
) -> tuple[pd.Series, pd.DataFrame, Dict[str, float], int, float]:
    eq, sel_hist, met, trades_n, turnover, _ = ors.simulate_periodic_pool_mtm(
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
        core_slots_by_rebalance=core_slots_by_decision,
        corr_threshold_by_rebalance=corr_threshold_by_decision,
        score_adjust_by_rebalance=score_adjust_by_decision,
    )
    equity = eq.set_index("date")["equity"].astype(float).sort_index()
    return equity, sel_hist, met, int(trades_n), float(turnover)


def main() -> int:
    p = argparse.ArgumentParser(description="导出 U192 月度轮动：宏观门控/主线弱过滤的对比评估 Excel")
    p.add_argument("--base-params", required=True, help="基准参数JSON（含 selection.weights + selection.candidate_pool 等）")
    p.add_argument("--config-json", default="", help="可选：直接读取 sweep_u192_monthly_regime_gate.py 输出的 params JSON")

    p.add_argument("--trades", default="交易明细_20260103_211114_clean_ohlc.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--market-structure", default="总量策略/data/market_structure/daily_market_structure.pkl")
    p.add_argument("--trend-liquidity", default="总量策略/data/market_indicators/trend_liquidity_ratio_latest.pkl")
    p.add_argument("--trend-liquidity-kama", default="总量策略/data/market_indicators/trend_liquidity_ratio_kama_latest.pkl")

    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2025-12-31")

    # manual candidate config (ignored if --config-json provided)
    p.add_argument("--kama-low-z", type=float, default=-0.8)
    p.add_argument("--kama-high-z", type=float, default=0.8)
    p.add_argument("--kama-slope-days", type=int, default=20)
    p.add_argument("--use-hs300-filter", action="store_true")
    p.add_argument("--mainline-filter", action="store_true")
    p.add_argument("--mainline-active", default="spring,summer")
    p.add_argument("--mainline-bonus", type=float, default=0.0, help="主线软偏置：对主线行业相关指数加分（0=关闭）")
    p.add_argument(
        "--mainline-bonus-method",
        default="name",
        choices=["name", "exposure", "stage"],
        help="主线软偏置打分来源：name=按指数名称token匹配行业；exposure=按成分股行业暴露；stage=基于市场结构阶段(新进Top10/持续时间)+行业暴露",
    )
    p.add_argument(
        "--index-exposure-cache-dir",
        default="总量策略/data/cache/index_industry_exposure_u192",
        help="指数->行业暴露缓存目录（build_u192_index_industry_exposure_cache.py 生成）",
    )
    p.add_argument(
        "--index-exposure-max-stale-days",
        type=int,
        default=120,
        help="成分股权重快照过期阈值（决策日-快照日>该值则不加分；0=不限制）",
    )
    p.add_argument("--stage-early-age-max", type=int, default=20, help="stage: 早期阈值(天)，<=该值视为早期主线；0=仅按新进Top10")
    p.add_argument("--stage-late-age-min", type=int, default=120, help="stage: 后期阈值(天)，>=该值视为后期主线")
    p.add_argument("--stage-mid-weight", type=float, default=0.3, help="stage: 中期主线行业权重(乘在amount-rank强度上)")
    p.add_argument("--stage-late-weight", type=float, default=0.0, help="stage: 后期主线行业权重(可为负，代表反向惩罚)")
    p.add_argument("--stage-dynamic-enabled", action="store_true", help="启用基于stage_m(早期主线占比)的动态调参")
    p.add_argument("--stage-dynamic-center", type=float, default=0.5, help="stage动态调参中心点(0.5对称)")
    p.add_argument("--stage-dynamic-buffer-amp", type=int, default=0)
    p.add_argument("--stage-dynamic-delta-amp", type=float, default=0.0)
    p.add_argument("--stage-dynamic-minhold-amp", type=int, default=0)
    p.add_argument("--stage-dynamic-core-slots-amp", type=int, default=0)
    p.add_argument("--stage-dynamic-corr-threshold-amp", type=float, default=0.0)
    p.add_argument("--mainline-bonus-active", default="spring,summer", help="哪些regime启用主线软偏置（逗号分隔）")

    p.add_argument("--overheat-penalty", type=float, default=0.0, help="拥挤/过热惩罚：对极端拥挤且放量+短动量高的指数扣分（0=关闭）")
    p.add_argument("--overheat-crowding-bad-th", type=float, default=0.9)
    p.add_argument("--overheat-mom-th", type=float, default=0.8)
    p.add_argument("--overheat-amt-th", type=float, default=0.8)
    p.add_argument("--overheat-risk-off-mul", type=float, default=1.5)
    p.add_argument("--overheat-risk-on-mul", type=float, default=0.8)
    p.add_argument("--overheat-neutral-mul", type=float, default=1.0)
    p.add_argument(
        "--candidate-method",
        default="",
        choices=["", "effectiveness_rank", "hybrid_eff_mom", "effectiveness"],
        help="候选池方法（空=沿用 base-params 或 config-json）",
    )
    p.add_argument("--candidate-w-eff", type=float, default=None, help="hybrid_eff_mom 时有效（空=沿用 base-params 或 config-json）")
    p.add_argument("--dynamic-center", type=float, default=0.5)
    p.add_argument("--dynamic-buffer-amp", type=int, default=0)
    p.add_argument("--dynamic-delta-amp", type=float, default=0.0)
    p.add_argument("--dynamic-minhold-amp", type=int, default=0)

    p.add_argument("--out", default="", help="输出xlsx（默认写到归档目录）")
    args = p.parse_args()

    weights, base_obj = _load_base_params(str(args.base_params))
    sel = base_obj.get("selection") or {}

    pool_size = int(base_obj.get("pool_size", 4))
    core_slots = int(sel.get("core_slots", 0))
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
    cand_method_base = str(cp.get("method", "effectiveness_rank")).strip() or "effectiveness_rank"
    cand_w_eff_base = float(cp.get("w_eff", 0.65))

    # load data
    universe, code_to_name = _load_universe_and_names(str(args.trades))
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=smooth_window,
        poshold_source=poshold_source,
        position_hold_threshold=position_hold_threshold,
    )

    # benchmark (HS300)
    hs300_close: Optional[pd.Series] = None
    if "000300" in indicators and "close" in indicators["000300"].columns:
        hs300_close = pd.to_numeric(indicators["000300"]["close"], errors="coerce").dropna()
    else:
        bench = ors.load_indicators(str(args.processed_dir), ["000300"]).get("000300")
        if bench is not None and not bench.empty and "close" in bench.columns:
            hs300_close = pd.to_numeric(bench["close"], errors="coerce").dropna()
    if hs300_close is None or hs300_close.empty:
        raise RuntimeError("无法读取 000300 的 close，用于计算基准胜率")

    # window prep
    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)
    prep = wf.prepare_window(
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

    cfg = _load_candidate_config(args)

    cand_method = str(args.candidate_method).strip() or str(cfg.candidate_method).strip() or str(cand_method_base)
    cand_method = cand_method.strip() or "effectiveness_rank"

    cand_w_eff = float(cand_w_eff_base)
    if args.candidate_w_eff is not None:
        cand_w_eff = float(args.candidate_w_eff)
    elif str(cfg.candidate_method).strip():
        cand_w_eff = float(cfg.candidate_w_eff)

    if cand_method == "hybrid_eff_mom":
        cand = ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            ranked_by_rebalance=prep.ranked_by_decision,
            universe=prep.universe,
            topk=int(cand_topk),
            w_eff=float(cand_w_eff),
            eff_w_mean=float(cand_w_mean),
            eff_w_tstat=float(cand_w_tstat),
            eff_w_win=float(cand_w_win),
            eff_w_n=float(cand_w_n),
            min_trades=int(cand_min_trades),
            max_stale_days=int(cand_max_stale),
            min_close_obs=int(cand_min_close_obs),
        )
    elif cand_method == "effectiveness":
        cand = ors.build_effectiveness_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            strat_feats_by_rebalance=prep.strat_feats_by_decision,
            universe=prep.universe,
            topk=int(cand_topk),
            min_trades=int(cand_min_trades),
            min_expect=float(cp.get("min_expect", 0.007)),
            min_tstat=float(cp.get("min_tstat", 2.0)),
            max_stale_days=int(cand_max_stale),
            min_close_obs=int(cand_min_close_obs),
        )
    else:
        cand = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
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
    elig_base = _merge_eligibility(base=prep.eligible_by_decision, extra=cand, min_needed=int(pool_size))

    # baseline
    eq_base, sel_base, met_base, trades_base, turn_base = _simulate_once(
        prep=prep,
        weights=weights,
        eligible_by_decision=elig_base,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer_base=buffer_base,
        delta_base=delta_base,
        min_hold_base=min_hold_base,
    )

    # candidate
    m, reg_map, hs_map, allow_by_decision, dyn_table_placeholder = _build_candidate_env(
        prep=prep,
        code_to_name=code_to_name,
        cfg=cfg,
        market_structure_path=str(args.market_structure),
        trend_liquidity_path=str(args.trend_liquidity),
        trend_liquidity_kama_path=str(args.trend_liquidity_kama),
        pool_size=pool_size,
    )

    elig_cand = elig_base
    if bool(cfg.mainline_filter):
        elig_cand = _apply_mainline_soft_filter(
            eligible=elig_cand,
            allow_by_decision=allow_by_decision,
            active_regimes=set(cfg.mainline_active),
            regime_by_decision=reg_map,
            min_needed=int(pool_size),
        )

    core_slots_by: Optional[Dict[pd.Timestamp, int]] = None
    if bool(cfg.throttle_core_slots_by_hs300):
        mapping = {str(k): int(v) for k, v in cfg.throttle_core_slots_by_hs300.items()}
        core_slots_by = {}
        for d in prep.decision_dates:
            d = pd.to_datetime(d)
            hs = str(hs_map.get(d, "transition"))
            v = mapping.get(hs)
            if v is None:
                continue
            core_slots_by[d] = int(max(0, min(int(pool_size), int(v))))

    corr_threshold_by: Optional[Dict[pd.Timestamp, float]] = None
    if bool(cfg.throttle_corr_threshold_by_hs300):
        mapping_f = {str(k): float(v) for k, v in cfg.throttle_corr_threshold_by_hs300.items()}
        corr_threshold_by = {}
        for d in prep.decision_dates:
            d = pd.to_datetime(d)
            hs = str(hs_map.get(d, "transition"))
            v = mapping_f.get(hs)
            if v is None:
                continue
            corr_threshold_by[d] = float(np.clip(float(v), 0.0, 1.0))

    ms_df = None
    need_ms = str(cfg.mainline_bonus_method).strip().lower() == "stage" or bool(cfg.stage_dynamic_enabled)
    if need_ms or bool(cfg.mainline_filter) or float(cfg.mainline_bonus) > 0:
        try:
            ms_df = pd.read_pickle(str(args.market_structure))
        except Exception:
            ms_df = None

    stage_strength_by_ind: Optional[Dict[pd.Timestamp, Dict[str, float]]] = None
    stage_table: Optional[pd.DataFrame] = None
    stage_m: Optional[pd.Series] = None
    if ms_df is not None and need_ms:
        stage_strength_by_ind, stage_table, stage_m = _build_market_structure_stage_by_decision(
            market_structure_df=ms_df,
            decision_dates=prep.decision_dates,
            early_age_max=int(cfg.stage_early_age_max),
            late_age_min=int(cfg.stage_late_age_min),
            mid_weight=float(cfg.stage_mid_weight),
            late_weight=float(cfg.stage_late_weight),
        )

    # macro dynamic maps (from trend_liquidity ratio m)
    macro_buffer_by: Optional[Dict[pd.Timestamp, int]] = None
    macro_delta_by: Optional[Dict[pd.Timestamp, float]] = None
    macro_minhold_by: Optional[Dict[pd.Timestamp, int]] = None
    if any([int(cfg.buffer_amp) != 0, float(cfg.delta_amp) != 0.0, int(cfg.minhold_amp) != 0]):
        bbuf, bdel, bmh, _ = tl.build_dynamic_params(
            prep.decision_dates,
            m,
            base_buffer=buffer_base,
            base_delta=delta_base,
            buffer_amp=int(cfg.buffer_amp),
            delta_amp=float(cfg.delta_amp),
            center=float(cfg.center),
            base_min_hold=min_hold_base,
            min_hold_amp=int(cfg.minhold_amp),
        )
        macro_buffer_by, macro_delta_by, macro_minhold_by = bbuf, bdel, bmh

    # stage dynamic maps (from stage_m)
    stage_buffer_by: Optional[Dict[pd.Timestamp, int]] = None
    stage_delta_by: Optional[Dict[pd.Timestamp, float]] = None
    stage_minhold_by: Optional[Dict[pd.Timestamp, int]] = None
    stage_core_slots_by: Optional[Dict[pd.Timestamp, int]] = None
    stage_corr_threshold_by: Optional[Dict[pd.Timestamp, float]] = None
    if bool(cfg.stage_dynamic_enabled) and stage_m is not None and not stage_m.empty:
        sbuf, sdel, smh, stage_dyn = tl.build_dynamic_params(
            prep.decision_dates,
            stage_m,
            base_buffer=buffer_base,
            base_delta=delta_base,
            buffer_amp=int(cfg.stage_dynamic_buffer_amp),
            delta_amp=float(cfg.stage_dynamic_delta_amp),
            center=float(cfg.stage_dynamic_center),
            base_min_hold=min_hold_base,
            min_hold_amp=int(cfg.stage_dynamic_minhold_amp),
        )
        stage_buffer_by, stage_delta_by, stage_minhold_by = sbuf, sdel, smh

        # core_slots / corr_threshold use the same diff = center - m
        stage_core_slots_by = {}
        stage_corr_threshold_by = {}
        for d in prep.decision_dates:
            d = pd.to_datetime(d)
            mv = float(stage_m.get(d, np.nan))
            if not np.isfinite(mv):
                mv = 0.5
            diff = float(cfg.stage_dynamic_center) - float(mv)
            cs = int(int(core_slots) + int(round(int(cfg.stage_dynamic_core_slots_amp) * diff)))
            cs = int(max(0, min(int(pool_size), cs)))
            stage_core_slots_by[d] = cs
            ct = float(float(corr_threshold) - float(cfg.stage_dynamic_corr_threshold_amp) * diff)
            ct = float(np.clip(ct, 0.0, 1.0))
            stage_corr_threshold_by[d] = ct

    # combine maps (macro + stage)
    buffer_by = None
    delta_by = None
    minhold_by = None
    if any([macro_buffer_by, stage_buffer_by]):
        buffer_by = _combine_dynamic_maps(
            decision_dates=prep.decision_dates,
            base_value=float(buffer_base),
            macro_map={k: float(v) for k, v in (macro_buffer_by or {}).items()} if macro_buffer_by is not None else None,
            stage_map={k: float(v) for k, v in (stage_buffer_by or {}).items()} if stage_buffer_by is not None else None,
            clamp_min=0.0,
            clamp_max=None,
        )
        buffer_by = {k: int(round(v)) for k, v in buffer_by.items()}
    if any([macro_delta_by, stage_delta_by]):
        delta_by = _combine_dynamic_maps(
            decision_dates=prep.decision_dates,
            base_value=float(delta_base),
            macro_map={k: float(v) for k, v in (macro_delta_by or {}).items()} if macro_delta_by is not None else None,
            stage_map={k: float(v) for k, v in (stage_delta_by or {}).items()} if stage_delta_by is not None else None,
            clamp_min=0.0,
            clamp_max=None,
        )
    if any([macro_minhold_by, stage_minhold_by]):
        minhold_by = _combine_dynamic_maps(
            decision_dates=prep.decision_dates,
            base_value=float(min_hold_base),
            macro_map={k: float(v) for k, v in (macro_minhold_by or {}).items()} if macro_minhold_by is not None else None,
            stage_map={k: float(v) for k, v in (stage_minhold_by or {}).items()} if stage_minhold_by is not None else None,
            clamp_min=0.0,
            clamp_max=None,
        )
        minhold_by = {k: int(round(v)) for k, v in minhold_by.items()}

    # dyn table (unified)
    dyn_table = dyn_table_placeholder.copy()
    dyn_table["buffer"] = dyn_table["decision_date"].map(lambda d: int(buffer_by.get(pd.to_datetime(d), int(buffer_base))) if buffer_by is not None else int(buffer_base))
    dyn_table["score_keep_delta"] = dyn_table["decision_date"].map(
        lambda d: float(delta_by.get(pd.to_datetime(d), float(delta_base))) if delta_by is not None else float(delta_base)
    )
    dyn_table["min_hold_rebalances"] = dyn_table["decision_date"].map(
        lambda d: int(minhold_by.get(pd.to_datetime(d), int(min_hold_base))) if minhold_by is not None else int(min_hold_base)
    )
    if stage_m is not None and not stage_m.empty:
        dyn_table["stage_m"] = dyn_table["decision_date"].map(lambda d: float(stage_m.get(pd.to_datetime(d), np.nan)))
    else:
        dyn_table["stage_m"] = np.nan
    if stage_table is not None and not stage_table.empty:
        dyn_table = dyn_table.merge(stage_table, on="decision_date", how="left")
    else:
        dyn_table["top_n"] = np.nan
        dyn_table["new_n"] = np.nan
        dyn_table["turnover"] = np.nan
        dyn_table["early_n"] = np.nan
        dyn_table["early_ratio"] = np.nan
        dyn_table["avg_age"] = np.nan
        dyn_table["med_age"] = np.nan
        dyn_table["max_age"] = np.nan

    if core_slots_by is not None:
        dyn_table["core_slots"] = dyn_table["decision_date"].map(lambda d: int(core_slots_by.get(pd.to_datetime(d), int(core_slots))))
    else:
        dyn_table["core_slots"] = int(core_slots)
    if corr_threshold_by is not None:
        dyn_table["corr_threshold"] = dyn_table["decision_date"].map(lambda d: float(corr_threshold_by.get(pd.to_datetime(d), float(corr_threshold))))
    else:
        dyn_table["corr_threshold"] = float(corr_threshold)

    # apply stage dynamic to core/corr on top of hs300 throttles
    if stage_core_slots_by is not None:
        base_core_map = core_slots_by if core_slots_by is not None else {pd.to_datetime(d): int(core_slots) for d in prep.decision_dates}
        comb = {}
        for d in prep.decision_dates:
            d = pd.to_datetime(d)
            v0 = int(base_core_map.get(d, int(core_slots)))
            v1 = int(stage_core_slots_by.get(d, int(core_slots)))
            v = int(v0) + int(v1 - int(core_slots))
            comb[d] = int(max(0, min(int(pool_size), v)))
        core_slots_by = comb
        dyn_table["core_slots"] = dyn_table["decision_date"].map(lambda d: int(core_slots_by.get(pd.to_datetime(d), int(core_slots))))
    if stage_corr_threshold_by is not None:
        base_corr_map = corr_threshold_by if corr_threshold_by is not None else {pd.to_datetime(d): float(corr_threshold) for d in prep.decision_dates}
        comb2 = {}
        for d in prep.decision_dates:
            d = pd.to_datetime(d)
            v0 = float(base_corr_map.get(d, float(corr_threshold)))
            v1 = float(stage_corr_threshold_by.get(d, float(corr_threshold)))
            v = float(v0) + float(v1 - float(corr_threshold))
            comb2[d] = float(np.clip(v, 0.0, 1.0))
        corr_threshold_by = comb2
        dyn_table["corr_threshold"] = dyn_table["decision_date"].map(lambda d: float(corr_threshold_by.get(pd.to_datetime(d), float(corr_threshold))))

    score_adjust_by: Optional[Dict[pd.Timestamp, Dict[str, float]]] = None
    if float(cfg.mainline_bonus) > 0 or float(cfg.overheat_penalty) > 0:
        score_adjust_by = {pd.to_datetime(d): {} for d in prep.decision_dates}

    if score_adjust_by is not None and float(cfg.mainline_bonus) > 0:
        method = str(cfg.mainline_bonus_method or "name").strip().lower()
        strength_by_dec = {}
        if method == "stage":
            ind_strength = stage_strength_by_ind or {}
            strength_by_dec = _build_exposure_alignment_by_decision(
                industry_strength_by_decision=ind_strength,
                decision_dates=prep.decision_dates,
                universe=universe,
                exposure_cache_dir=str(cfg.mainline_exposure_cache_dir),
                max_stale_days=int(cfg.mainline_exposure_max_stale_days),
            )
        elif method == "exposure":
            if ms_df is not None:
                strength_by_dec = _build_mainline_strength_by_decision_exposure(
                    market_structure_df=ms_df,
                    decision_dates=prep.decision_dates,
                    universe=universe,
                    exposure_cache_dir=str(cfg.mainline_exposure_cache_dir),
                    max_stale_days=int(cfg.mainline_exposure_max_stale_days),
                )
        else:
            if ms_df is not None:
                strength_by_dec = _build_mainline_strength_by_decision(
                    market_structure_df=ms_df,
                    decision_dates=prep.decision_dates,
                    code_to_name=code_to_name,
                )
        active = set([str(x) for x in cfg.mainline_bonus_active if str(x).strip()])
        for d in prep.decision_dates:
            d = pd.to_datetime(d)
            reg = str(reg_map.get(d, "neutral"))
            hs = str(hs_map.get(d, "transition"))
            if active and reg not in active:
                continue
            if bool(cfg.use_hs300_filter) and hs == "risk_off":
                continue
            s = strength_by_dec.get(d, {})
            if not s:
                continue
            for code, strength in s.items():
                v = float(strength)
                if not np.isfinite(v) or v == 0.0:
                    continue
                code_s = str(code)
                score_adjust_by[d][code_s] = score_adjust_by[d].get(code_s, 0.0) + float(cfg.mainline_bonus) * float(v)

    if score_adjust_by is not None and float(cfg.overheat_penalty) > 0:
        oh = _build_overheat_adjust_by_decision(
            ranked_by_decision=prep.ranked_by_decision,
            decision_dates=prep.decision_dates,
            hs300_by_decision=hs_map,
            regime_by_decision=reg_map,
            crowding_bad_th=float(cfg.overheat_crowding_bad_th),
            mom_th=float(cfg.overheat_mom_th),
            amt_th=float(cfg.overheat_amt_th),
            penalty=float(cfg.overheat_penalty),
            risk_off_mul=float(cfg.overheat_risk_off_mul),
            risk_on_mul=float(cfg.overheat_risk_on_mul),
            neutral_mul=float(cfg.overheat_neutral_mul),
        )
        for d, adj in oh.items():
            d = pd.to_datetime(d)
            for code, delta in adj.items():
                score_adjust_by[d][str(code)] = score_adjust_by[d].get(str(code), 0.0) + float(delta)

    if score_adjust_by is not None:
        score_adjust_by = {d: v for d, v in score_adjust_by.items() if isinstance(v, dict) and v}
        if not score_adjust_by:
            score_adjust_by = None

    eq_cand, sel_cand, met_cand, trades_cand, turn_cand = _simulate_once(
        prep=prep,
        weights=weights,
        eligible_by_decision=elig_cand,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer_base=buffer_base,
        delta_base=delta_base,
        min_hold_base=min_hold_base,
        buffer_by_decision=buffer_by,
        delta_by_decision=delta_by,
        min_hold_by_decision=minhold_by,
        core_slots_by_decision=core_slots_by,
        corr_threshold_by_decision=corr_threshold_by,
        score_adjust_by_decision=score_adjust_by,
    )

    # returns vs HS300
    m_base = _period_returns(eq_base, hs300_close, "ME")
    q_base = _period_returns(eq_base, hs300_close, "QE")
    y_base = _period_returns(eq_base, hs300_close, "YE")
    m_cand = _period_returns(eq_cand, hs300_close, "ME")
    q_cand = _period_returns(eq_cand, hs300_close, "QE")
    y_cand = _period_returns(eq_cand, hs300_close, "YE")

    def _merge_period(base_df: pd.DataFrame, cand_df: pd.DataFrame) -> pd.DataFrame:
        base_df = base_df.rename(columns={"strategy": "baseline", "diff": "baseline_alpha", "win": "baseline_win"})
        cand_df = cand_df.rename(columns={"strategy": "candidate", "diff": "candidate_alpha", "win": "candidate_win"})
        out = base_df[["baseline", "hs300", "baseline_alpha", "baseline_win"]].join(
            cand_df[["candidate", "candidate_alpha", "candidate_win"]],
            how="outer",
        )
        out = out.sort_index()
        return out

    monthly = _merge_period(m_base, m_cand)
    quarterly = _merge_period(q_base, q_cand)
    yearly = _merge_period(y_base, y_cand)

    def _win_rate(df: pd.DataFrame, col: str) -> float:
        s = df[col]
        s = s.dropna()
        return float(s.mean()) if len(s) else float("nan")

    summary = pd.DataFrame(
        [
            {
                "case": "baseline",
                "cagr": float(met_base.get("cagr", np.nan)),
                "max_drawdown": float(met_base.get("max_drawdown", np.nan)),
                "calmar": float(met_base.get("calmar", np.nan)),
                "trades": int(trades_base),
                "turnover": float(turn_base),
                "monthly_winrate_vs_hs300": _win_rate(monthly, "baseline_win"),
                "quarterly_winrate_vs_hs300": _win_rate(quarterly, "baseline_win"),
            },
            {
                "case": "candidate",
                "cagr": float(met_cand.get("cagr", np.nan)),
                "max_drawdown": float(met_cand.get("max_drawdown", np.nan)),
                "calmar": float(met_cand.get("calmar", np.nan)),
                "trades": int(trades_cand),
                "turnover": float(turn_cand),
                "monthly_winrate_vs_hs300": _win_rate(monthly, "candidate_win"),
                "quarterly_winrate_vs_hs300": _win_rate(quarterly, "candidate_win"),
            },
        ]
    )

    # next period pool (last decision_date)
    next_pool = ""
    if not sel_cand.empty:
        last = sel_cand.sort_values("decision_date").iloc[-1]
        next_pool = str(last.get("selected", ""))

    cfg_rows = [
        ("base_params", str(args.base_params)),
        ("config_json", str(args.config_json) if str(args.config_json).strip() else "(manual flags)"),
        ("trades", str(args.trades)),
        ("processed_dir", str(args.processed_dir)),
        ("start", str(start.date())),
        ("end", str(end.date())),
        ("candidate_pool_method", str(cand_method)),
        ("candidate_pool_w_eff", float(cand_w_eff) if np.isfinite(float(cand_w_eff)) else np.nan),
        ("pool_size", int(pool_size)),
        ("core_slots", int(core_slots)),
        ("buffer_base", int(buffer_base)),
        ("score_keep_delta_base", float(delta_base)),
        ("min_hold_base", int(min_hold_base)),
        ("use_hs300_filter", bool(cfg.use_hs300_filter)),
        ("mainline_filter", bool(cfg.mainline_filter)),
        ("mainline_active", ",".join(cfg.mainline_active)),
        ("mainline_bonus", float(cfg.mainline_bonus)),
        ("mainline_bonus_method", str(cfg.mainline_bonus_method)),
        ("index_exposure_cache_dir", str(cfg.mainline_exposure_cache_dir)),
        ("index_exposure_max_stale_days", int(cfg.mainline_exposure_max_stale_days)),
        ("mainline_bonus_active", ",".join(cfg.mainline_bonus_active)),
        ("stage_early_age_max", int(cfg.stage_early_age_max)),
        ("stage_late_age_min", int(cfg.stage_late_age_min)),
        ("stage_mid_weight", float(cfg.stage_mid_weight)),
        ("stage_late_weight", float(cfg.stage_late_weight)),
        ("stage_dynamic_enabled", bool(cfg.stage_dynamic_enabled)),
        ("stage_dynamic_center", float(cfg.stage_dynamic_center)),
        ("stage_dynamic_buffer_amp", int(cfg.stage_dynamic_buffer_amp)),
        ("stage_dynamic_delta_amp", float(cfg.stage_dynamic_delta_amp)),
        ("stage_dynamic_minhold_amp", int(cfg.stage_dynamic_minhold_amp)),
        ("stage_dynamic_core_slots_amp", int(cfg.stage_dynamic_core_slots_amp)),
        ("stage_dynamic_corr_threshold_amp", float(cfg.stage_dynamic_corr_threshold_amp)),
        ("overheat_penalty", float(cfg.overheat_penalty)),
        ("overheat_crowding_bad_th", float(cfg.overheat_crowding_bad_th)),
        ("overheat_mom_th", float(cfg.overheat_mom_th)),
        ("overheat_amt_th", float(cfg.overheat_amt_th)),
        ("overheat_risk_off_mul", float(cfg.overheat_risk_off_mul)),
        ("overheat_risk_on_mul", float(cfg.overheat_risk_on_mul)),
        ("overheat_neutral_mul", float(cfg.overheat_neutral_mul)),
        ("throttle_core_slots_by_hs300", json.dumps(cfg.throttle_core_slots_by_hs300, ensure_ascii=False)),
        ("throttle_corr_threshold_by_hs300", json.dumps(cfg.throttle_corr_threshold_by_hs300, ensure_ascii=False)),
        ("center", float(cfg.center)),
        ("buffer_amp", int(cfg.buffer_amp)),
        ("delta_amp", float(cfg.delta_amp)),
        ("minhold_amp", int(cfg.minhold_amp)),
        ("next_period_pool_from_last_decision_date", next_pool),
    ]
    cfg_df = pd.DataFrame(cfg_rows, columns=["key", "value"])

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = str(args.out).strip() or f"归档_20260106_稳健版/xlsx/eval_u192_monthly_regimeGate_{ts}.xlsx"

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        cfg_df.to_excel(writer, sheet_name="config", index=False)

        pd.DataFrame({"code": universe, "name": [code_to_name.get(c, "") for c in universe]}).to_excel(
            writer, sheet_name="universe", index=False
        )

        eq_base.rename("equity").reset_index().to_excel(writer, sheet_name="equity_baseline", index=False)
        eq_cand.rename("equity").reset_index().to_excel(writer, sheet_name="equity_candidate", index=False)

        sel_base.to_excel(writer, sheet_name="sel_baseline", index=False)
        sel_cand.to_excel(writer, sheet_name="sel_candidate", index=False)

        dyn_table.to_excel(writer, sheet_name="dynamic_params", index=False)

        monthly.reset_index().rename(columns={"index": "date"}).to_excel(writer, sheet_name="monthly", index=False)
        quarterly.reset_index().rename(columns={"index": "date"}).to_excel(writer, sheet_name="quarterly", index=False)
        yearly.reset_index().rename(columns={"index": "date"}).to_excel(writer, sheet_name="yearly", index=False)

    print(f"OK -> {out}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
