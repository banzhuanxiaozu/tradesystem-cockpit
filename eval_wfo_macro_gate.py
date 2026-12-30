"""
在“严格滚动WFO的年度权重”之上，测试“宏观门控攻/守切换”是否优于：
- 每年固定防守
- 每年固定进攻
- （可选）上一版WFO：按 val 年挑选下一年攻/守（在原WFO报告里）

核心思路（更接近实盘）：
- 横截面权重：沿用你已跑出的 WFO weights_by_year（每个 test 年固定）
- 攻/守切换：不再用“上一年val表现”这种后验/滞后选择器，
  改用“趋势流动性比例×KAMA 的 regime + HS300 risk_off 门控”，在每个 decision_date 决定下期规则。

输出：
- Excel：summary/config + 多条净值曲线 + 每期选池 + 每期宏观状态与选择的规则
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
from sweep_u192_monthly_regime_gate import _hs300_regime


@dataclass(frozen=True)
class Rule:
    name: str
    core_slots: int
    corr_threshold: float
    corr_with_core: bool = True
    buffer: int = 6
    score_keep_delta: float = 0.0
    min_hold_rebalances: int = 2


def _asof_align_obj(series: pd.Series, dates: List[pd.Timestamp], default: str = "neutral") -> pd.Series:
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


def _load_weights_by_year(wfo_report: str) -> Dict[int, Dict[str, float]]:
    df = pd.read_excel(wfo_report, sheet_name="weights_by_year")
    if df.empty:
        raise RuntimeError("weights_by_year 为空（请检查 wfo 报告）")
    out: Dict[int, Dict[str, float]] = {}
    for y, g in df.groupby("test_year"):
        w = {str(r["feature"]): float(r["weight"]) for _, r in g.iterrows()}
        out[int(y)] = ors.normalize_weights(w)
    return out


def _load_candidate_cfg(base_params: str) -> tuple[dict, dict, int]:
    obj = json.loads(Path(base_params).read_text(encoding="utf-8"))
    sel = obj.get("selection") or {}
    cand = sel.get("candidate_pool") or {}
    strat = sel.get("strategy_features") or {}
    smooth = int(sel.get("smooth_window", 20))
    return cand, strat, smooth


def _build_candidate_pool(prep: wf.WindowPrep, cand: dict) -> Dict[pd.Timestamp, set[str]]:
    if not isinstance(cand, dict) or not bool(cand.get("enabled", True)):
        return {}

    method = str(cand.get("method", "effectiveness_rank")).strip()
    topk = int(cand.get("pool_size", 50))
    min_trades = int(cand.get("min_trades", 10))
    max_stale_days = int(cand.get("max_stale_days", 10))
    min_close_obs = int(cand.get("min_close_obs", 252))

    if method == "effectiveness_rank":
        w = cand.get("effectiveness_rank_weights") or {}
        return ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            strat_feats_by_rebalance=prep.strat_feats_by_decision,
            universe=prep.universe,
            topk=topk,
            min_trades=min_trades,
            w_mean=float(w.get("str_mean", 0.4)),
            w_tstat=float(w.get("str_tstat", 0.3)),
            w_win=float(w.get("str_win", 0.2)),
            w_n=float(w.get("str_n", 0.1)),
            max_stale_days=max_stale_days,
            min_close_obs=min_close_obs,
        )

    if method == "effectiveness":
        return ors.build_effectiveness_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            strat_feats_by_rebalance=prep.strat_feats_by_decision,
            universe=prep.universe,
            topk=topk,
            min_trades=min_trades,
            min_expect=float(cand.get("min_expect", 0.007)),
            min_tstat=float(cand.get("min_tstat", 2.0)),
            max_stale_days=max_stale_days,
            min_close_obs=min_close_obs,
        )

    if method == "hybrid_eff_mom":
        return ors.build_hybrid_eff_mom_topk_eligibility_by_rebalance(
            indicators=prep.indicators,
            strat_feats_by_rebalance=prep.strat_feats_by_decision,
            ranked_by_rebalance=prep.ranked_by_decision,
            universe=prep.universe,
            topk=topk,
            w_eff=float(cand.get("w_eff", 0.65)),
            min_trades=min_trades,
            max_stale_days=max_stale_days,
            min_close_obs=min_close_obs,
        )

    raise ValueError(f"不支持的 candidate_pool.method: {method}")


def _make_weights_by_decision(prep: wf.WindowPrep, weights_by_year: Dict[int, Dict[str, float]]) -> Dict[pd.Timestamp, Dict[str, float]]:
    out: Dict[pd.Timestamp, Dict[str, float]] = {}
    for rb_date in prep.rebalance_dates:
        rb_date = pd.to_datetime(rb_date)
        asof = pd.to_datetime(prep.rebalance_map.get(rb_date, rb_date))
        y = int(rb_date.year)
        w = weights_by_year.get(y)
        if w is None:
            # fallback: use nearest previous year available
            prev_years = [yy for yy in weights_by_year.keys() if int(yy) <= y]
            if not prev_years:
                prev_years = sorted(weights_by_year.keys())
            pick = max(prev_years)
            w = weights_by_year[pick]
        out[asof] = dict(w)
    return out


def _make_macro_gate_rule_map(
    *,
    prep: wf.WindowPrep,
    rule_def: Rule,
    rule_mid: Optional[Rule],
    rule_att: Rule,
    ratio_path: str,
    kama_path: str,
    low_z: float,
    high_z: float,
    slope_days: int,
    use_hs300_filter: bool,
    attack_regimes: set[str],
    mid_regimes: set[str],
    attack_m_threshold: Optional[float],
    hs300_risk_off_to_mid: bool,
) -> tuple[
    Dict[pd.Timestamp, int],
    Dict[pd.Timestamp, float],
    Dict[pd.Timestamp, int],
    Dict[pd.Timestamp, float],
    Dict[pd.Timestamp, int],
    pd.DataFrame,
]:
    ratio = tl.load_series(ratio_path)
    kama = tl.load_series(kama_path)
    m_daily, table = tl.build_macro_m_kama_regime(ratio=ratio, kama=kama, low_z=float(low_z), high_z=float(high_z), slope_days=int(slope_days))
    m = tl.asof_align(m_daily, prep.decision_dates).astype(float)
    regime_s = _asof_align_obj(table["regime"].astype(str), prep.decision_dates, default="neutral")
    hs300_s = pd.Series([_hs300_regime(prep.indicators, d) for d in pd.to_datetime(prep.decision_dates)], index=pd.to_datetime(prep.decision_dates), dtype=object)

    core_slots_map: Dict[pd.Timestamp, int] = {}
    corr_thr_map: Dict[pd.Timestamp, float] = {}
    buffer_map: Dict[pd.Timestamp, int] = {}
    delta_map: Dict[pd.Timestamp, float] = {}
    minhold_map: Dict[pd.Timestamp, int] = {}
    rows = []
    for d in pd.to_datetime(prep.decision_dates):
        reg = str(regime_s.loc[d])
        hs = str(hs300_s.loc[d])
        mm = float(m.loc[d]) if d in m.index else np.nan

        # rule decision
        pick = rule_def
        reason = "default_def"
        if bool(use_hs300_filter) and hs == "risk_off":
            if bool(hs300_risk_off_to_mid) and rule_mid is not None:
                pick = rule_mid
                reason = "hs300_risk_off_to_mid"
            else:
                pick = rule_def
                reason = "hs300_risk_off"
        else:
            if attack_m_threshold is not None and np.isfinite(mm) and float(mm) >= float(attack_m_threshold):
                pick = rule_att
                reason = f"m>={float(attack_m_threshold):.2f}"
            elif reg in set(attack_regimes):
                pick = rule_att
                reason = f"regime_in({','.join(sorted(attack_regimes))})"
            elif rule_mid is not None and reg in set(mid_regimes):
                pick = rule_mid
                reason = f"regime_in_mid({','.join(sorted(mid_regimes))})"
            else:
                pick = rule_def
                reason = "regime_not_attack"

        core_slots_map[pd.to_datetime(d)] = int(pick.core_slots)
        corr_thr_map[pd.to_datetime(d)] = float(pick.corr_threshold)
        buffer_map[pd.to_datetime(d)] = int(pick.buffer)
        delta_map[pd.to_datetime(d)] = float(pick.score_keep_delta)
        minhold_map[pd.to_datetime(d)] = int(pick.min_hold_rebalances)
        rows.append(
            {
                "decision_date": pd.to_datetime(d),
                "m": float(mm) if np.isfinite(mm) else np.nan,
                "regime": reg,
                "hs300": hs,
                "picked_rule": str(pick.name),
                "reason": reason,
                "core_slots": int(pick.core_slots),
                "corr_threshold": float(pick.corr_threshold),
                "buffer": int(pick.buffer),
                "score_keep_delta": float(pick.score_keep_delta),
                "min_hold_rebalances": int(pick.min_hold_rebalances),
            }
        )
    df = pd.DataFrame(rows).sort_values("decision_date").reset_index(drop=True)
    return core_slots_map, corr_thr_map, buffer_map, delta_map, minhold_map, df


def _simulate(
    *,
    prep: wf.WindowPrep,
    eligible: Dict[pd.Timestamp, set[str]],
    weights_by_decision: Dict[pd.Timestamp, Dict[str, float]],
    rule_default: Rule,
    core_slots_by_decision: Optional[Dict[pd.Timestamp, int]] = None,
    corr_thr_by_decision: Optional[Dict[pd.Timestamp, float]] = None,
    buffer_by_decision: Optional[Dict[pd.Timestamp, int]] = None,
    delta_by_decision: Optional[Dict[pd.Timestamp, float]] = None,
    minhold_by_decision: Optional[Dict[pd.Timestamp, int]] = None,
) -> tuple[pd.Series, pd.DataFrame, Dict[str, float], int, float, int, pd.Series]:
    eq_df, sel_df, met, executed, turnover, trades_by_year = ors.simulate_periodic_pool_mtm(
        trades=prep.trades_eval,
        indicators=prep.indicators,
        trading_dates=prep.calendar,
        rebalance_dates=prep.rebalance_dates,
        universe=prep.universe,
        pool_size=4,
        weights=next(iter(weights_by_decision.values())),  # base placeholder; overridden by weights_by_rebalance
        corr_lookback=120,
        corr_threshold=float(rule_default.corr_threshold),
        buffer=int(rule_default.buffer),
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        ranked_by_rebalance=prep.ranked_by_decision,
        corr_by_rebalance=prep.corr_by_decision,
        eligible_by_rebalance=eligible,
        core_codes=[],
        core_slots=int(rule_default.core_slots),
        corr_skip_core=(not bool(rule_default.corr_with_core)) if int(rule_default.core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(rule_default.score_keep_delta),
        min_hold_rebalances=int(rule_default.min_hold_rebalances),
        weights_by_rebalance=weights_by_decision,
        core_slots_by_rebalance=core_slots_by_decision,
        corr_threshold_by_rebalance=corr_thr_by_decision,
        buffer_by_rebalance=buffer_by_decision,
        score_keep_delta_by_rebalance=delta_by_decision,
        min_hold_rebalances_by_rebalance=minhold_by_decision,
    )
    equity = eq_df.set_index("date")["equity"].astype(float).sort_index()
    max_trades_y = int(pd.to_numeric(trades_by_year, errors="coerce").max()) if trades_by_year is not None and not trades_by_year.empty else 0
    return equity, sel_df, met, int(executed), float(turnover), int(max_trades_y), trades_by_year


def main() -> int:
    p = argparse.ArgumentParser(description="用宏观门控替代val选择器：评估攻/守切换（基于WFO年度权重）")
    p.add_argument("--wfo-report", default="归档_20260106_稳健版/xlsx/wfo_rolling_yearly_train5_val1_test1_2019to2025_trials150_v2.xlsx")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument(
        "--base-params",
        default="归档_20260106_稳健版/params/u192_monthly_candidate50_valSelect_train2016_2021_val2022_2023_test2024_2025_robustCalmar_trainDD007_trials600_20260108.json",
        help="读取 candidate_pool/strategy_features/smooth_window 参数",
    )
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--frequency", default="monthly", choices=["monthly", "quarterly"])
    p.add_argument("--rebalance-timing", default="period_end", choices=["period_end", "period_start"])

    p.add_argument("--trend-liquidity", default="总量策略/data/market_indicators/trend_liquidity_ratio_latest.pkl")
    p.add_argument("--trend-liquidity-kama", default="总量策略/data/market_indicators/trend_liquidity_ratio_kama_latest.pkl")
    p.add_argument("--kama-low-z", type=float, default=-0.8)
    p.add_argument("--kama-high-z", type=float, default=0.8)
    p.add_argument("--kama-slope-days", type=int, default=20)
    p.add_argument("--use-hs300-filter", action="store_true", help="HS300 risk_off 强制防守")

    p.add_argument("--attack-regimes", default="spring,summer", help="regime 命中则使用进攻（逗号分隔）")
    p.add_argument("--mid-regimes", default="", help="可选：中性模式regime集合（逗号分隔），其余未命中则为防守")
    p.add_argument("--attack-m-threshold", type=float, default=None, help="可选：若提供，则 m>=阈值 直接进攻（优先级高于attack-regimes）")
    p.add_argument("--def-buffer", type=int, default=6)
    p.add_argument("--def-minhold", type=int, default=2)
    p.add_argument("--mid-buffer", type=int, default=4)
    p.add_argument("--mid-minhold", type=int, default=1)
    p.add_argument("--attack-buffer", type=int, default=2, help="进攻模式的 buffer（建议小一些，让切换能生效）")
    p.add_argument("--attack-minhold", type=int, default=0, help="进攻模式的 min_hold_rebalances（建议小一些）")
    p.add_argument("--hs300-risk-off-to-mid", action="store_true", help="若启用 --use-hs300-filter，则 risk_off 用 mid 而非 def")

    p.add_argument("--out", default="")
    args = p.parse_args()

    weights_by_year = _load_weights_by_year(str(args.wfo_report))
    universe = _load_universe_from_trades(str(args.trades))
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    indicators = ors.load_indicators(str(args.processed_dir), universe)

    cand_cfg, strat_cfg, smooth_window = _load_candidate_cfg(str(args.base_params))
    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source="position_opt_hold",
        position_hold_threshold=50.0,
    )

    prep = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=pd.to_datetime(args.start),
        end_cut=pd.to_datetime(args.end),
        frequency=str(args.frequency),
        rebalance_timing=str(args.rebalance_timing),
        corr_lookback=120,
        smooth_window=int(smooth_window),
        str_lookback_days=int(strat_cfg.get("str_lookback_days", 1095)),
        str_shrink_k=float(strat_cfg.get("str_shrink_k", 10.0)),
        str_min_trades=int(strat_cfg.get("str_min_trades_tstat", 5)),
        elig_min_trades=int(strat_cfg.get("elig_min_trades", 0)),
    )
    eligible = _build_candidate_pool(prep, cand_cfg)
    weights_by_decision = _make_weights_by_decision(prep, weights_by_year)

    # 注意：若只切换 core_slots/corr_threshold，但 buffer/min_hold 太粘，可能导致“看似切了规则但选池完全不变”
    rule_def = Rule(
        name="def_core3_corr095",
        core_slots=3,
        corr_threshold=0.95,
        buffer=int(args.def_buffer),
        min_hold_rebalances=int(args.def_minhold),
    )
    rule_mid = None
    mid_regimes = set([x.strip() for x in str(args.mid_regimes).split(",") if x.strip()])
    if mid_regimes:
        rule_mid = Rule(
            name="mid_core2_corr097",
            core_slots=2,
            corr_threshold=0.97,
            buffer=int(args.mid_buffer),
            min_hold_rebalances=int(args.mid_minhold),
        )
    # 进攻：更愿意换到更强势（通常降低粘性，避免切换失效）
    rule_att = Rule(
        name="att_core1_corr098",
        core_slots=1,
        corr_threshold=0.98,
        buffer=int(args.attack_buffer),
        min_hold_rebalances=int(args.attack_minhold),
    )
    # 进攻但粘性与防守一致（用于分离“攻守参数”与“粘性参数”的影响）
    rule_att_sticky = Rule(
        name="att_core1_corr098_stickyLikeDef",
        core_slots=1,
        corr_threshold=0.98,
        buffer=int(rule_def.buffer),
        min_hold_rebalances=int(rule_def.min_hold_rebalances),
    )

    attack_regimes = set([x.strip() for x in str(args.attack_regimes).split(",") if x.strip()]) or {"spring", "summer"}

    core_map, corr_map, buf_map, del_map, mh_map, macro_df = _make_macro_gate_rule_map(
        prep=prep,
        rule_def=rule_def,
        rule_mid=rule_mid,
        rule_att=rule_att,
        ratio_path=str(args.trend_liquidity),
        kama_path=str(args.trend_liquidity_kama),
        low_z=float(args.kama_low_z),
        high_z=float(args.kama_high_z),
        slope_days=int(args.kama_slope_days),
        use_hs300_filter=bool(args.use_hs300_filter),
        attack_regimes=set(attack_regimes),
        mid_regimes=set(mid_regimes),
        attack_m_threshold=float(args.attack_m_threshold) if args.attack_m_threshold is not None else None,
        hs300_risk_off_to_mid=bool(args.hs300_risk_off_to_mid),
    )

    # simulate
    eq_def, sel_def, met_def, tr_def, turn_def, maxtr_def, byy_def = _simulate(
        prep=prep,
        eligible=eligible,
        weights_by_decision=weights_by_decision,
        rule_default=rule_def,
        core_slots_by_decision=None,
        corr_thr_by_decision=None,
    )
    eq_att, sel_att, met_att, tr_att, turn_att, maxtr_att, byy_att = _simulate(
        prep=prep,
        eligible=eligible,
        weights_by_decision=weights_by_decision,
        rule_default=rule_att,
        core_slots_by_decision=None,
        corr_thr_by_decision=None,
    )
    eq_att_s, sel_att_s, met_att_s, tr_att_s, turn_att_s, maxtr_att_s, byy_att_s = _simulate(
        prep=prep,
        eligible=eligible,
        weights_by_decision=weights_by_decision,
        rule_default=rule_att_sticky,
        core_slots_by_decision=None,
        corr_thr_by_decision=None,
    )

    eq_gate, sel_gate, met_gate, tr_gate, turn_gate, maxtr_gate, byy_gate = _simulate(
        prep=prep,
        eligible=eligible,
        weights_by_decision=weights_by_decision,
        rule_default=rule_def,
        core_slots_by_decision=core_map,
        corr_thr_by_decision=corr_map,
        buffer_by_decision=buf_map,
        delta_by_decision=del_map,
        minhold_by_decision=mh_map,
    )

    def _row(name: str, met: dict, trades: int, turn: float, maxtr: int) -> dict:
        return {
            "strategy": name,
            "start": pd.to_datetime(args.start),
            "end": pd.to_datetime(args.end),
            "cagr": float(met.get("cagr", np.nan)),
            "max_drawdown": float(met.get("max_drawdown", np.nan)),
            "calmar": float(met.get("calmar", np.nan)),
            "trades": int(trades),
            "max_trades_per_year": int(maxtr),
            "turnover_per_rebalance": float(turn),
        }

    summary = pd.DataFrame(
        [
            _row("always_defense_core3_corr0.95", met_def, tr_def, turn_def, maxtr_def),
            _row("always_attack_core1_corr0.98", met_att, tr_att, turn_att, maxtr_att),
            _row("always_attack_core1_corr0.98_stickyLikeDef", met_att_s, tr_att_s, turn_att_s, maxtr_att_s),
            _row(f"macro_gate_attack_regimes={','.join(sorted(attack_regimes))}", met_gate, tr_gate, turn_gate, maxtr_gate),
        ]
    )
    if rule_mid is not None:
        eq_mid, sel_mid, met_mid, tr_mid, turn_mid, maxtr_mid, byy_mid = _simulate(
            prep=prep,
            eligible=eligible,
            weights_by_decision=weights_by_decision,
            rule_default=rule_mid,
            core_slots_by_decision=None,
            corr_thr_by_decision=None,
        )
        summary = pd.concat(
            [
                summary,
                pd.DataFrame([_row("always_mid_core2_corr0.97", met_mid, tr_mid, turn_mid, maxtr_mid)]),
            ],
            ignore_index=True,
        )

    cfg_rows = [
        ("wfo_report", str(args.wfo_report)),
        ("trades", str(args.trades)),
        ("processed_dir", str(args.processed_dir)),
        ("base_params", str(args.base_params)),
        ("start", str(args.start)),
        ("end", str(args.end)),
        ("frequency", str(args.frequency)),
        ("rebalance_timing", str(args.rebalance_timing)),
        ("trend_liquidity", str(args.trend_liquidity)),
        ("trend_liquidity_kama", str(args.trend_liquidity_kama)),
        ("kama_low_z", float(args.kama_low_z)),
        ("kama_high_z", float(args.kama_high_z)),
        ("kama_slope_days", int(args.kama_slope_days)),
        ("use_hs300_filter", bool(args.use_hs300_filter)),
        ("attack_regimes", ",".join(sorted(attack_regimes))),
        ("mid_regimes", ",".join(sorted(mid_regimes))),
        ("attack_m_threshold", float(args.attack_m_threshold) if args.attack_m_threshold is not None else ""),
        ("def_buffer", int(rule_def.buffer)),
        ("def_minhold", int(rule_def.min_hold_rebalances)),
        ("mid_buffer", int(rule_mid.buffer) if rule_mid is not None else ""),
        ("mid_minhold", int(rule_mid.min_hold_rebalances) if rule_mid is not None else ""),
        ("attack_buffer", int(rule_att.buffer)),
        ("attack_minhold", int(rule_att.min_hold_rebalances)),
        ("hs300_risk_off_to_mid", bool(args.hs300_risk_off_to_mid)),
        ("candidate_pool", json.dumps(cand_cfg, ensure_ascii=False)),
        ("strategy_features", json.dumps(strat_cfg, ensure_ascii=False)),
        ("weights_years", ",".join(map(str, sorted(weights_by_year.keys())))),
    ]
    config = pd.DataFrame(cfg_rows, columns=["key", "value"])

    out = str(args.out).strip()
    if not out:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = f"归档_20260106_稳健版/xlsx/eval_macro_gate_on_wfo_weights_{stamp}.xlsx"
    out = str(Path(out))
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        config.to_excel(writer, sheet_name="config", index=False)
        macro_df.to_excel(writer, sheet_name="macro_gate", index=False)

        pd.DataFrame({"date": eq_def.index, "equity": eq_def.values}).to_excel(writer, sheet_name="equity_def", index=False)
        pd.DataFrame({"date": eq_att.index, "equity": eq_att.values}).to_excel(writer, sheet_name="equity_att", index=False)
        pd.DataFrame({"date": eq_att_s.index, "equity": eq_att_s.values}).to_excel(writer, sheet_name="equity_att_sticky", index=False)
        pd.DataFrame({"date": eq_gate.index, "equity": eq_gate.values}).to_excel(writer, sheet_name="equity_gate", index=False)
        if rule_mid is not None:
            pd.DataFrame({"date": eq_mid.index, "equity": eq_mid.values}).to_excel(writer, sheet_name="equity_mid", index=False)

        sel_def.to_excel(writer, sheet_name="sel_def", index=False)
        sel_att.to_excel(writer, sheet_name="sel_att", index=False)
        sel_att_s.to_excel(writer, sheet_name="sel_att_sticky", index=False)
        sel_gate.to_excel(writer, sheet_name="sel_gate", index=False)
        if rule_mid is not None:
            sel_mid.to_excel(writer, sheet_name="sel_mid", index=False)

        byy_def.rename("trades").reset_index().rename(columns={"index": "year"}).to_excel(writer, sheet_name="trades_by_year_def", index=False)
        byy_att.rename("trades").reset_index().rename(columns={"index": "year"}).to_excel(writer, sheet_name="trades_by_year_att", index=False)
        byy_att_s.rename("trades").reset_index().rename(columns={"index": "year"}).to_excel(writer, sheet_name="trades_by_year_att_sticky", index=False)
        byy_gate.rename("trades").reset_index().rename(columns={"index": "year"}).to_excel(writer, sheet_name="trades_by_year_gate", index=False)
        if rule_mid is not None:
            byy_mid.rename("trades").reset_index().rename(columns={"index": "year"}).to_excel(writer, sheet_name="trades_by_year_mid", index=False)

    print(f"Done. Saved: {out}")
    print(summary)
    return 0


def _load_universe_from_trades(trades_xlsx: str) -> List[str]:
    df = pd.read_excel(trades_xlsx, usecols=["指数代码"])
    codes = df["指数代码"].dropna().map(ors.normalize_index_code)
    codes = [c for c in codes.astype(str).tolist() if str(c).strip()]
    return sorted(dict.fromkeys(codes))


if __name__ == "__main__":
    raise SystemExit(main())
