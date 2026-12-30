"""
评估：U192（月度、period_end）攻势版 baseline，在“连续运行口径”下的粘性优化方向（不引入未来信息）。

动机：
- 你已经确认“窗口内重启 vs 连续运行”存在路径依赖（open trades / buffer / min_hold 会锁住槽位并级联）。
- baseline 的常规旋钮（buffer/min_hold/score_keep_delta）在连续口径下已接近局部最优，
  想进一步探索更“专业”的粘性机制：软粘性（turnover penalty / hysteresis）与 core/satellite 分离粘性。

本脚本只改“选池粘性”：
- 不改底层交易信号（交易明细 buy/sell 仍由 POSITION 策略生成）
- 不改 14 因子权重
- 不改 Top50 候选池逻辑（3y rolling effectiveness_rank）

输出：Excel（summary）
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import optimize_rotation_score as ors
import walk_forward_overfit_check as wf
from sweep_u192_monthly_regime_gate import _load_universe_and_names, _merge_eligibility


def _parse_date(s: str) -> pd.Timestamp:
    s = str(s).strip()
    if not s:
        raise ValueError("date 为空")
    return pd.to_datetime(s)


def _max_trades_per_year(trades_by_year: pd.Series) -> int:
    if trades_by_year is None or trades_by_year.empty:
        return 0
    v = pd.to_numeric(trades_by_year, errors="coerce")
    return int(v.max()) if v.notna().any() else 0


def _simulate_one(
    *,
    prep: wf.WindowPrep,
    weights: Dict[str, float],
    pool_size: int,
    core_slots: int,
    corr_with_core: bool,
    corr_lookback: int,
    corr_threshold: float,
    eligible_by_decision: Dict[pd.Timestamp, set[str]],
    # stickiness knobs
    buffer: int,
    score_keep_delta: float,
    min_hold_rebalances: int,
    keep_bonus: float,
    keep_bonus_core: Optional[float] = None,
    keep_bonus_sat: Optional[float] = None,
    buffer_core: Optional[int] = None,
    buffer_sat: Optional[int] = None,
    score_keep_delta_core: Optional[float] = None,
    score_keep_delta_sat: Optional[float] = None,
    min_hold_rebalances_core: Optional[int] = None,
    min_hold_rebalances_sat: Optional[int] = None,
) -> Tuple[Dict[str, float], int, float, int]:
    _, _, met, executed, turnover, trades_by_year = ors.simulate_periodic_pool_mtm(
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
        keep_bonus=float(keep_bonus),
        keep_bonus_core=keep_bonus_core,
        keep_bonus_sat=keep_bonus_sat,
        buffer_core=buffer_core,
        buffer_sat=buffer_sat,
        score_keep_delta_core=score_keep_delta_core,
        score_keep_delta_sat=score_keep_delta_sat,
        min_hold_rebalances_core=min_hold_rebalances_core,
        min_hold_rebalances_sat=min_hold_rebalances_sat,
    )
    return met, int(executed), float(turnover), _max_trades_per_year(trades_by_year)


def main() -> int:
    p = argparse.ArgumentParser(description="U192 monthly attack: stickiness soft eval (continuous run)")
    p.add_argument("--base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2026-01-09")
    p.add_argument("--out", default="", help="输出Excel路径（默认写到归档目录）")
    args = p.parse_args()

    start = _parse_date(args.start)
    end = _parse_date(args.end)
    if start >= end:
        raise ValueError("start 必须 < end")

    base = json.loads(Path(str(args.base_params)).read_text(encoding="utf-8"))
    sel = base.get("selection") or {}
    weights = ors.normalize_weights({str(k): float(v) for k, v in (sel.get("weights") or {}).items()})
    if not weights:
        raise ValueError("base-params 未提供 selection.weights")

    pool_size = int(base.get("pool_size", 4))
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
    str_min_trades_tstat = int(strat.get("str_min_trades_tstat", 5))
    elig_min_trades = int(strat.get("elig_min_trades", 0))

    cp = sel.get("candidate_pool", {}) if isinstance(sel.get("candidate_pool", {}), dict) else {}
    cand_topk = int(cp.get("pool_size", 50))
    cand_min_trades = int(cp.get("min_trades", 10))
    cand_max_stale = int(cp.get("max_stale_days", 10))
    cand_min_close_obs = int(cp.get("min_close_obs", 252))
    eff_w = cp.get("effectiveness_rank_weights", {}) if isinstance(cp.get("effectiveness_rank_weights", {}), dict) else {}
    cand_w_mean = float(eff_w.get("str_mean", 0.4))
    cand_w_tstat = float(eff_w.get("str_tstat", 0.3))
    cand_w_win = float(eff_w.get("str_win", 0.2))
    cand_w_n = float(eff_w.get("str_n", 0.1))

    universe, _ = _load_universe_and_names(str(args.trades))
    trades_all_global = ors.load_trades(str(args.trades), universe=universe)
    if not trades_all_global:
        raise RuntimeError("未加载到交易记录（trades为空）")

    indicators = ors.load_indicators(str(args.processed_dir), universe)
    ors.add_derived_features(
        indicators,
        smooth_window=int(smooth_window),
        poshold_source=str(poshold_source),
        position_hold_threshold=float(position_hold_threshold),
    )

    prep = wf.prepare_window(
        trades_all_global=trades_all_global,
        indicators=indicators,
        universe=universe,
        start_cut=start,
        end_cut=end,
        frequency="monthly",
        rebalance_timing="period_end",
        corr_lookback=int(corr_lookback),
        smooth_window=int(smooth_window),
        str_lookback_days=int(str_lookback_days),
        str_shrink_k=float(str_shrink_k),
        str_min_trades=int(str_min_trades_tstat),
        elig_min_trades=int(elig_min_trades),
    )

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
    elig = _merge_eligibility(base=prep.eligible_by_decision, extra=cand_base, min_needed=int(pool_size))

    # 小网格：以“软粘性”替代纯硬 min_hold；并探索 core/sat 分离
    keep_bonuses = [0.0, 0.01, 0.02, 0.03, 0.05]
    buffers = [0, 2, 4, buffer_base]
    min_holds = [0, 1, min_hold_base]

    variants: List[Dict[str, Any]] = []

    # baseline
    variants.append(
        {
            "name": "baseline",
            "buffer": int(buffer_base),
            "min_hold": int(min_hold_base),
            "delta": float(delta_base),
            "keep_bonus": 0.0,
        }
    )

    # 1) 在 baseline 上叠加 keep_bonus（更软的“留仓奖励”）
    for kb in [0.01, 0.02, 0.03]:
        variants.append(
            {
                "name": f"baseline_keepBonus{kb:.2f}",
                "buffer": int(buffer_base),
                "min_hold": int(min_hold_base),
                "delta": float(delta_base),
                "keep_bonus": float(kb),
            }
        )

    # 2) 用 keep_bonus 替代 min_hold（让“换”变成“必须明显更强才换”）
    for b in buffers:
        for mh in min_holds:
            for kb in keep_bonuses:
                if b == int(buffer_base) and mh == int(min_hold_base) and abs(kb) < 1e-12:
                    continue
                if abs(kb) < 1e-12 and mh == 0 and b == 0:
                    # 这等价于“完全不粘”，通常只会增加噪声；不跑
                    continue
                variants.append(
                    {
                        "name": f"soft_b{int(b)}_mh{int(mh)}_kb{kb:.2f}",
                        "buffer": int(b),
                        "min_hold": int(mh),
                        "delta": float(delta_base),
                        "keep_bonus": float(kb),
                    }
                )

    # 3) core/satellite 分离（核心更粘，卫星更灵活）
    # 仅在 core_slots>0 时有意义
    if int(core_slots) > 0:
        for mh_sat in [0, 1, int(min_hold_base)]:
            variants.append(
                {
                    "name": f"coreStick_mhCore{int(min_hold_base)}_mhSat{int(mh_sat)}",
                    "buffer": int(buffer_base),
                    "min_hold": int(min_hold_base),
                    "delta": float(delta_base),
                    "keep_bonus": 0.0,
                    "min_hold_core": int(min_hold_base),
                    "min_hold_sat": int(mh_sat),
                }
            )
        for kb_sat in [0.01, 0.02, 0.03]:
            variants.append(
                {
                    "name": f"coreStick_kbCore0.02_kbSat{kb_sat:.2f}_mhSat1",
                    "buffer": int(buffer_base),
                    "min_hold": int(min_hold_base),
                    "delta": float(delta_base),
                    "keep_bonus": 0.0,
                    "keep_bonus_core": 0.02,
                    "keep_bonus_sat": float(kb_sat),
                    "min_hold_core": int(min_hold_base),
                    "min_hold_sat": 1,
                }
            )

    # run
    rows: List[dict] = []
    for v in variants:
        met, trades_n, turnover, max_trades_py = _simulate_one(
            prep=prep,
            weights=weights,
            pool_size=pool_size,
            core_slots=core_slots,
            corr_with_core=corr_with_core,
            corr_lookback=corr_lookback,
            corr_threshold=corr_threshold,
            eligible_by_decision=elig,
            buffer=int(v["buffer"]),
            score_keep_delta=float(v["delta"]),
            min_hold_rebalances=int(v["min_hold"]),
            keep_bonus=float(v.get("keep_bonus", 0.0)),
            keep_bonus_core=v.get("keep_bonus_core"),
            keep_bonus_sat=v.get("keep_bonus_sat"),
            buffer_core=v.get("buffer_core"),
            buffer_sat=v.get("buffer_sat"),
            score_keep_delta_core=v.get("delta_core"),
            score_keep_delta_sat=v.get("delta_sat"),
            min_hold_rebalances_core=v.get("min_hold_core"),
            min_hold_rebalances_sat=v.get("min_hold_sat"),
        )
        rows.append(
            {
                "name": str(v["name"]),
                "buffer": int(v["buffer"]),
                "min_hold": int(v["min_hold"]),
                "score_keep_delta": float(v["delta"]),
                "keep_bonus": float(v.get("keep_bonus", 0.0)),
                "keep_bonus_core": v.get("keep_bonus_core"),
                "keep_bonus_sat": v.get("keep_bonus_sat"),
                "min_hold_core": v.get("min_hold_core"),
                "min_hold_sat": v.get("min_hold_sat"),
                "cagr": float(met.get("cagr", np.nan)),
                "max_drawdown": float(met.get("max_drawdown", np.nan)),
                "calmar": float(met.get("calmar", np.nan)),
                "ulcer_index": float(met.get("ulcer_index", np.nan)),
                "recovery_days_from_trough": float(met.get("recovery_days_from_trough", np.nan)),
                "trades": int(trades_n),
                "max_trades_per_year": int(max_trades_py),
                "turnover_per_rebalance": float(turnover),
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["calmar", "cagr", "trades"], ascending=[False, False, True]).reset_index(drop=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = str(args.out).strip()
    if not out:
        out = f"归档_20260106_稳健版/xlsx/eval_u192_monthly_attack_stickinessSoft_{start.date()}_to{end.date()}_{ts}.xlsx"

    with pd.ExcelWriter(out) as writer:
        df.to_excel(writer, index=False, sheet_name="summary")

    print("Done:", out)
    print(df.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

