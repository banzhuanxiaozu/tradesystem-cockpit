"""
Gate experiment: 用 000905(中证500) 的「周线下行趋势 + 周线ADX」在两套权重间切换（攻/守）。

用户确认的 gate 定义（本脚本仅实现这一版）：
- “空趋势”= 周线 BASICTREND_DOWN_SHORT == 1
  计算口径（与 指数策略/annotate_trades_with_weekly_trend_adx.py 一致）：
    1) DMN > DMP
    2) ADX > DMP
    3) close < MA30
    4) MA60.diff() < 0
- 当 “空趋势=1 且 ADX < 40” -> 使用 防守权重
- 其他情况 -> 使用 进攻权重（含强熊：空趋势=1 且 ADX>=40 仍走进攻）

决策时点（无未来信息）：
- 轮动策略使用 rebalance_timing=period_end：在“调仓日(周期起始日)”执行调仓，
  但使用“asof=上一周期末(决策日)”的指标/周线 gate 来决定选池与权重。
  （与 walk_forward_overfit_check._make_rebalance_map/optimize_rotation_score.simulate_periodic_pool_mtm 一致）

输出：
- 一个 Excel：summary / gate_000905_weekly / equity_* / sel_* / quarterly
便于你直接“打开excel”看。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import optimize_rotation_score as ors
import portfolio_rebalance_sim as prs
import walk_forward_overfit_check as wf


def _parse_range(s: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    parts = str(s).split("..")
    if len(parts) != 2:
        raise ValueError(f"--eval-window 格式应为 'YYYY-MM-DD..YYYY-MM-DD'，但收到: {s}")
    return pd.to_datetime(parts[0].strip()), pd.to_datetime(parts[1].strip())


def _load_weights_and_sel(path: str) -> Tuple[Dict[str, float], dict, dict]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    sel = obj.get("selection") or {}
    if not isinstance(sel, dict):
        raise ValueError("params.selection 格式不正确（应为dict）")
    weights = sel.get("weights") or {}
    if not isinstance(weights, dict) or not weights:
        raise ValueError("params.selection.weights 为空或格式不正确")
    weights = ors.normalize_weights({str(k): float(v) for k, v in weights.items()})
    return weights, obj, sel


def _load_universe_and_names(trades_xlsx: str) -> Tuple[List[str], Dict[str, str]]:
    df = pd.read_excel(trades_xlsx, usecols=["指数代码", "指数名称"])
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
        d = pd.to_datetime(d)
        s2 = set(s)
        b = base.get(d)
        if b:
            inter = set(b).intersection(s2)
            out[d] = inter if len(inter) >= int(min_needed) else s2
        else:
            out[d] = s2
    return out


@dataclass(frozen=True)
class WeeklyGateRow:
    weekly_date: pd.Timestamp
    adx: float
    down_short: int


def _load_weekly_gate_series(weekly_csv: str) -> pd.DataFrame:
    df = pd.read_csv(weekly_csv)
    if "date" not in df.columns:
        raise ValueError(f"weekly file missing 'date': {weekly_csv}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"weekly file empty after date parse: {weekly_csv}")

    required = {"DMP", "DMN", "ADX", "MA30", "MA60", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"weekly file missing columns {sorted(missing)}: {weekly_csv}")

    dmp = pd.to_numeric(df["DMP"], errors="coerce")
    dmn = pd.to_numeric(df["DMN"], errors="coerce")
    adx = pd.to_numeric(df["ADX"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    ma30 = pd.to_numeric(df["MA30"], errors="coerce")
    ma60 = pd.to_numeric(df["MA60"], errors="coerce")
    ma60_slope = ma60.diff()

    down = (dmn > dmp) & (adx > dmp) & (close < ma30) & (ma60_slope < 0)
    df["BASICTREND_DOWN_SHORT"] = down.fillna(False).astype(int)
    df["ADX"] = adx
    return df[["date", "ADX", "BASICTREND_DOWN_SHORT"]].copy()


def _asof_pick_weekly_row(weekly: pd.DataFrame, asof: pd.Timestamp) -> Optional[WeeklyGateRow]:
    if weekly.empty:
        return None
    w = weekly
    pos = int(w["date"].searchsorted(pd.to_datetime(asof), side="right") - 1)
    if pos < 0:
        return None
    row = w.iloc[pos]
    dt = pd.to_datetime(row["date"])
    adx = float(pd.to_numeric(row["ADX"], errors="coerce"))
    down = int(pd.to_numeric(row["BASICTREND_DOWN_SHORT"], errors="coerce"))
    if not np.isfinite(adx):
        adx = float("nan")
    if not np.isfinite(float(down)):
        down = 0
    return WeeklyGateRow(weekly_date=dt, adx=adx, down_short=down)


def _gate_state(row: Optional[WeeklyGateRow], *, adx_th: float) -> str:
    if row is None:
        return "attack"
    if int(row.down_short) == 1 and np.isfinite(float(row.adx)) and float(row.adx) < float(adx_th):
        return "defense"
    return "attack"


def _period_returns(equity: pd.Series, freq: str) -> pd.Series:
    eq = pd.to_numeric(equity, errors="coerce").dropna()
    if eq.empty:
        return pd.Series(dtype=float)
    grp = eq.groupby(eq.index.to_period(freq))
    out = grp.apply(lambda s: float(s.iloc[-1] / s.iloc[0] - 1.0) if len(s) >= 2 else np.nan)
    out.index = out.index.to_timestamp(how="end")
    return out.sort_index()


def _bench_equity_from_close(close: pd.Series) -> pd.Series:
    s = pd.to_numeric(close, errors="coerce").dropna()
    if s.empty:
        return pd.Series(dtype=float)
    s = s.sort_index()
    return (s / float(s.iloc[0])).astype(float)


def _win_rate(a: pd.Series, b: pd.Series) -> float:
    df = pd.DataFrame({"a": a, "b": b}).dropna()
    if df.empty:
        return float("nan")
    return float((df["a"] > df["b"]).mean())


def _simulate(
    *,
    prep: wf.WindowPrep,
    weights: Dict[str, float],
    weights_by_decision: Optional[Dict[pd.Timestamp, Dict[str, float]]],
    eligible_by_decision: Dict[pd.Timestamp, set[str]],
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    buffer: int,
    score_keep_delta: float,
    min_hold_rebalances: int,
    cash_annual_rate: float,
    single_side_fee: float,
    catchup_entry: bool,
) -> Tuple[pd.Series, pd.DataFrame, Dict[str, float], int, float]:
    # 1) 先用 slot simulator 生成“每次调仓的选池”(selection_df)（不计现金利息；组合层面统一处理）
    _eq0, sel, _met0, _executed0, turnover, _ = ors.simulate_periodic_pool_mtm(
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
        eligible_by_rebalance=eligible_by_decision,
        core_codes=[],
        core_slots=int(core_slots),
        corr_skip_core=(not bool(corr_with_core)) if int(core_slots) > 0 else False,
        rebalance_map=prep.rebalance_map,
        score_keep_delta=float(score_keep_delta),
        min_hold_rebalances=int(min_hold_rebalances),
        weights_by_rebalance=weights_by_decision,
        cash_annual_rate=0.0,
    )

    # 2) 用 portfolio simulator 做“组合层面”月度等权再平衡（更贴近实盘口径）
    targets_by_date = prs.build_targets_by_date(trading_dates=prep.calendar, selection_df=sel, pool_size=int(pool_size))
    eq_s, executed, _by_year, _stats = prs.simulate_eqw_rebalance_equity(
        trading_dates=prep.calendar,
        targets_by_date=targets_by_date,
        close_matrix=prep.close_matrix,
        trade_lookup_idx=prep.trade_lookup_idx,
        date_to_idx=prep.date_to_idx,
        pool_size=int(pool_size),
        core_slots=int(core_slots),
        cash_annual_rate=float(cash_annual_rate),
        single_side_fee=float(single_side_fee),
        rebalance_dates=prep.rebalance_dates,
        force_close_end_keys=set(),
        catchup_entry=bool(catchup_entry),
    )
    met = ors.compute_mtm_metrics(eq_s)
    equity = eq_s.astype(float).sort_index()
    return equity, sel, met, int(executed), float(turnover)


def main() -> int:
    p = argparse.ArgumentParser(description="Weekly gate (000905) switching between attack/defense weights")
    p.add_argument("--attack-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument(
        "--defense-params",
        default="归档_20260106_稳健版/params/u192_monthly_candidate50_valSelect_2019-01-01_2021-12-31_2022-01-01_2023-12-31_2024-01-01_2025-12-31_20260112_074848.json",
    )
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--weekly-000905", default="指数策略/processed_weekly/000905_weekly.csv")
    p.add_argument("--adx-th", type=float, default=40.0)
    p.add_argument("--eval-window", default="2022-01-01..2026-01-09")
    p.add_argument("--cash-annual-rate", type=float, default=0.015)
    p.add_argument("--single-side-fee", type=float, default=0.0001)
    p.add_argument("--no-catchup-entry", action="store_true", help="关闭 catch-up entry（默认开启）")
    p.add_argument("--out", default="")
    args = p.parse_args()

    w_attack, obj_attack, sel_attack = _load_weights_and_sel(str(args.attack_params))
    w_def, obj_def, sel_def = _load_weights_and_sel(str(args.defense_params))

    # selection params: use attack as canonical (defense should match, but keep robust)
    frequency = str(obj_attack.get("frequency", "monthly"))
    rebalance_timing = str(obj_attack.get("rebalance_timing", "period_end"))
    pool_size = int(obj_attack.get("pool_size", 4))
    core_slots = int(sel_attack.get("core_slots", 0))
    corr_with_core = bool(sel_attack.get("corr_with_core", True))
    corr_lookback = int(sel_attack.get("corr_lookback", 120))
    corr_threshold = float(sel_attack.get("corr_threshold", 0.98))
    buffer = int(sel_attack.get("buffer", 6))
    score_keep_delta = float(sel_attack.get("score_keep_delta", 0.0))
    min_hold_rebalances = int(sel_attack.get("min_hold_rebalances", 2))
    smooth_window = int(sel_attack.get("smooth_window", 20))
    poshold_source = str(sel_attack.get("poshold_source", "position_opt_hold"))
    position_hold_threshold = float(sel_attack.get("position_hold_threshold", 50.0))

    strat = sel_attack.get("strategy_features", {}) if isinstance(sel_attack.get("strategy_features", {}), dict) else {}
    str_lookback_days = int(strat.get("str_lookback_days", 504))
    str_shrink_k = float(strat.get("str_shrink_k", 10.0))
    str_min_trades_tstat = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    start_cut, end_cut = _parse_range(str(args.eval_window))

    universe, _ = _load_universe_and_names(str(args.trades))
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    if not trades_all_global:
        raise RuntimeError("未加载到交易记录（trades为空）")
    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=smooth_window,
        poshold_source=poshold_source,
        position_hold_threshold=position_hold_threshold,
    )

    prep = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=start_cut,
        end_cut=end_cut,
        frequency=frequency,
        rebalance_timing=rebalance_timing,
        corr_lookback=corr_lookback,
        smooth_window=smooth_window,
        str_lookback_days=str_lookback_days,
        str_shrink_k=str_shrink_k,
        str_min_trades=str_min_trades_tstat,
        elig_min_trades=elig_min_trades,
    )

    # candidate_pool: TopK effectiveness_rank（与 u192_monthly_attack runner 口径一致）
    cp = sel_attack.get("candidate_pool", {}) if isinstance(sel_attack.get("candidate_pool", {}), dict) else {}
    cand_topk = int(cp.get("pool_size", 50))
    cand_min_trades = int(cp.get("min_trades", 10))
    cand_max_stale = int(cp.get("max_stale_days", 10))
    cand_min_close_obs = int(cp.get("min_close_obs", 252))
    eff_w = cp.get("effectiveness_rank_weights", {}) if isinstance(cp.get("effectiveness_rank_weights", {}), dict) else {}
    cand_w_mean = float(eff_w.get("str_mean", 0.4))
    cand_w_tstat = float(eff_w.get("str_tstat", 0.3))
    cand_w_win = float(eff_w.get("str_win", 0.2))
    cand_w_n = float(eff_w.get("str_n", 0.1))

    cand_base = ors.build_effectiveness_rank_topk_eligibility_by_rebalance(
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
    eligible = _merge_eligibility(base=prep.eligible_by_decision, extra=cand_base, min_needed=int(pool_size))

    weekly = _load_weekly_gate_series(str(args.weekly_000905))
    decision_dates = list(prep.decision_dates)

    rows = []
    weights_by_decision: Dict[pd.Timestamp, Dict[str, float]] = {}
    for d in decision_dates:
        wrow = _asof_pick_weekly_row(weekly, pd.to_datetime(d))
        state = _gate_state(wrow, adx_th=float(args.adx_th))
        weights_by_decision[pd.to_datetime(d)] = w_def if state == "defense" else w_attack
        rows.append(
            {
                "decision_date": pd.to_datetime(d),
                "weekly_date": wrow.weekly_date if wrow is not None else pd.NaT,
                "weekly_adx": float(wrow.adx) if wrow is not None else np.nan,
                "BASICTREND_DOWN_SHORT": int(wrow.down_short) if wrow is not None else 0,
                "gate_state": state,
            }
        )
    gate_df = pd.DataFrame(rows).sort_values("decision_date")

    # simulate
    eq_attack, sel_attack_df, met_attack, trades_attack, turnover_attack = _simulate(
        prep=prep,
        weights=w_attack,
        weights_by_decision=None,
        eligible_by_decision=eligible,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        cash_annual_rate=float(args.cash_annual_rate),
        single_side_fee=float(args.single_side_fee),
        catchup_entry=(not bool(args.no_catchup_entry)),
    )
    eq_def, sel_def_df, met_def, trades_def, turnover_def = _simulate(
        prep=prep,
        weights=w_def,
        weights_by_decision=None,
        eligible_by_decision=eligible,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        cash_annual_rate=float(args.cash_annual_rate),
        single_side_fee=float(args.single_side_fee),
        catchup_entry=(not bool(args.no_catchup_entry)),
    )
    eq_gate, sel_gate_df, met_gate, trades_gate, turnover_gate = _simulate(
        prep=prep,
        weights=w_attack,
        weights_by_decision=weights_by_decision,
        eligible_by_decision=eligible,
        pool_size=pool_size,
        core_slots=core_slots,
        corr_with_core=corr_with_core,
        corr_lookback=corr_lookback,
        corr_threshold=corr_threshold,
        buffer=buffer,
        score_keep_delta=score_keep_delta,
        min_hold_rebalances=min_hold_rebalances,
        cash_annual_rate=float(args.cash_annual_rate),
        single_side_fee=float(args.single_side_fee),
        catchup_entry=(not bool(args.no_catchup_entry)),
    )

    # benchmark: HS300 from processed_data if available
    hs300 = ors.load_indicators(str(args.processed_dir), ["000300"]).get("000300")
    hs300_eq = pd.Series(dtype=float)
    if hs300 is not None and not hs300.empty and "close" in hs300.columns:
        hs300_eq = _bench_equity_from_close(pd.to_numeric(hs300["close"], errors="coerce"))
        hs300_eq = hs300_eq.reindex(eq_attack.index).ffill().dropna()

    q_attack = _period_returns(eq_attack, "Q")
    q_def = _period_returns(eq_def, "Q")
    q_gate = _period_returns(eq_gate, "Q")
    q_hs300 = _period_returns(hs300_eq, "Q") if not hs300_eq.empty else pd.Series(dtype=float)

    quarterly = pd.DataFrame(
        {
            "attack": q_attack,
            "defense": q_def,
            "gated": q_gate,
            "hs300": q_hs300,
        }
    ).sort_index()
    quarterly["gated_minus_attack"] = quarterly["gated"] - quarterly["attack"]
    quarterly["gated_minus_defense"] = quarterly["gated"] - quarterly["defense"]
    quarterly["gated_minus_hs300"] = quarterly["gated"] - quarterly["hs300"]

    summary_rows = []
    for name, met, trades_n, turnover in [
        ("attack", met_attack, trades_attack, turnover_attack),
        ("defense", met_def, trades_def, turnover_def),
        ("gated", met_gate, trades_gate, turnover_gate),
    ]:
        summary_rows.append(
            {
                "variant": name,
                "cagr": float(met.get("cagr", np.nan)),
                "max_drawdown": float(met.get("max_drawdown", np.nan)),
                "calmar": float(met.get("calmar", np.nan)),
                "ulcer_index": float(met.get("ulcer_index", np.nan)),
                "executed_trades": int(trades_n),
                "turnover_per_rebalance_avg": float(turnover),
                "quarterly_winrate_vs_hs300": _win_rate(quarterly[name], quarterly["hs300"]) if "hs300" in quarterly.columns else np.nan,
            }
        )
    summary = pd.DataFrame(summary_rows)

    out_path = str(args.out).strip()
    if not out_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"gate_000905_weekly_down_adx_eval_{ts}.xlsx"
    out_path = str(Path(out_path).resolve())

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        gate_df.to_excel(writer, sheet_name="gate_000905_weekly", index=False)

        eq_attack.reset_index().rename(columns={"index": "date", 0: "equity"}).to_excel(writer, sheet_name="equity_attack", index=False)
        eq_def.reset_index().rename(columns={"index": "date", 0: "equity"}).to_excel(writer, sheet_name="equity_defense", index=False)
        eq_gate.reset_index().rename(columns={"index": "date", 0: "equity"}).to_excel(writer, sheet_name="equity_gated", index=False)

        sel_attack_df.to_excel(writer, sheet_name="sel_attack", index=False)
        sel_def_df.to_excel(writer, sheet_name="sel_defense", index=False)
        sel_gate_df.to_excel(writer, sheet_name="sel_gated", index=False)

        quarterly.reset_index().rename(columns={"index": "quarter_end"}).to_excel(writer, sheet_name="quarterly", index=False)

        # config snapshot
        cfg = pd.DataFrame(
            [
                {"key": "attack_params", "value": str(args.attack_params)},
                {"key": "defense_params", "value": str(args.defense_params)},
                {"key": "trades", "value": str(args.trades)},
                {"key": "processed_dir", "value": str(args.processed_dir)},
                {"key": "weekly_000905", "value": str(args.weekly_000905)},
                {"key": "eval_window", "value": str(args.eval_window)},
                {"key": "frequency", "value": frequency},
                {"key": "rebalance_timing", "value": rebalance_timing},
                {"key": "pool_size", "value": pool_size},
                {"key": "core_slots", "value": core_slots},
                {"key": "corr_threshold", "value": corr_threshold},
                {"key": "corr_lookback", "value": corr_lookback},
                {"key": "buffer", "value": buffer},
                {"key": "score_keep_delta", "value": score_keep_delta},
                {"key": "min_hold_rebalances", "value": min_hold_rebalances},
                {"key": "cash_annual_rate", "value": float(args.cash_annual_rate)},
                {"key": "single_side_fee", "value": float(args.single_side_fee)},
                {"key": "catchup_entry", "value": (not bool(args.no_catchup_entry))},
                {"key": "adx_th", "value": float(args.adx_th)},
                {"key": "candidate_topk", "value": int(cand_topk)},
                {"key": "candidate_min_trades", "value": int(cand_min_trades)},
                {"key": "candidate_max_stale_days", "value": int(cand_max_stale)},
                {"key": "candidate_min_close_obs", "value": int(cand_min_close_obs)},
            ]
        )
        cfg.to_excel(writer, sheet_name="config", index=False)

    print(f"已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
