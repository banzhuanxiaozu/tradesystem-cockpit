"""
Sweep market-structure "stage/change" enhancements for U192 monthly rotation.

User objective: maximize CAGR (VAL=2022-2023) and verify on TEST=2024-2025.

Stage signal (market_structure):
- Top10+100bn industries from industry_top10_liquidity_start_dates
- new entrants vs previous decision_date
- duration/age from the stored start_date strings

Two steps:
1) Stage-based soft bias (score_adjust) using index constituent industry exposure.
2) Stage-driven dynamic params (buffer/min_hold/core/corr) using stage_m (early_ratio).

Outputs:
- sweep_stage_bias_val_*.xlsx and best reports for attack+robust
- sweep_stage_dynamic_val_*.xlsx and best reports for attack+robust
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _parse_list_floats(s: str) -> List[float]:
    out: List[float] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    return out


def _parse_list_ints(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(float(part)))
    return out


def _parse_window(s: str) -> Tuple[str, str]:
    s = str(s).strip()
    if ".." not in s:
        raise ValueError("window must be like YYYY-MM-DD..YYYY-MM-DD")
    a, b = s.split("..", 1)
    return a.strip(), b.strip()


def _run_export(cmd: List[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"export failed ({proc.returncode})\ncmd={' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    for line in (proc.stdout or "").splitlines()[::-1]:
        if "OK ->" in line:
            return line.split("OK ->", 1)[1].strip()
    raise RuntimeError(f"export succeeded but output path not found\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")


def _read_candidate_metrics(path: str) -> Dict[str, float]:
    df = pd.read_excel(path, sheet_name="summary")
    row = df[df["case"].astype(str) == "candidate"].iloc[0].to_dict()
    return {
        "cagr": float(row.get("cagr", np.nan)),
        "max_drawdown": float(row.get("max_drawdown", np.nan)),
        "calmar": float(row.get("calmar", np.nan)),
        "trades": float(row.get("trades", np.nan)),
        "turnover": float(row.get("turnover", np.nan)),
        "monthly_winrate_vs_hs300": float(row.get("monthly_winrate_vs_hs300", np.nan)),
        "quarterly_winrate_vs_hs300": float(row.get("quarterly_winrate_vs_hs300", np.nan)),
    }


def _build_regimegate_cfg(
    base_cfg_path: str,
    *,
    exposure_cache_dir: str,
    exposure_max_stale_days: int,
    bonus: float,
    stage_early_age_max: int,
    stage_late_age_min: int,
    stage_mid_weight: float,
    stage_late_weight: float,
    stage_dynamic: Optional[Dict[str, object]],
    out_path: str,
) -> str:
    obj = json.loads(Path(base_cfg_path).read_text(encoding="utf-8"))
    obj = dict(obj)
    obj["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    obj["name"] = (
        f"{obj.get('name','U192')}-stage(b={bonus},early={stage_early_age_max},late={stage_late_age_min},"
        f"mid={stage_mid_weight},lw={stage_late_weight})"
    )
    obj["mainline_bonus"] = {
        "enabled": bool(float(bonus) > 0),
        "active_regimes": ["spring", "summer"],
        "bonus": float(bonus),
        "method": "stage",
    }
    obj["index_exposure"] = {
        "method": "exposure",
        "cache_dir": str(exposure_cache_dir),
        "max_stale_days": int(exposure_max_stale_days),
    }
    obj["market_structure_stage"] = {
        "early_age_max": int(stage_early_age_max),
        "late_age_min": int(stage_late_age_min),
        "mid_weight": float(stage_mid_weight),
        "late_weight": float(stage_late_weight),
    }
    if stage_dynamic is not None:
        obj["stage_dynamic_mapping"] = dict(stage_dynamic)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(out)


def _merge_candidate_vs_candidate(
    *,
    baseline_xlsx: str,
    candidate_xlsx: str,
    out_xlsx: str,
    baseline_label: str,
    candidate_label: str,
) -> str:
    b = pd.read_excel(baseline_xlsx, sheet_name="summary")
    c = pd.read_excel(candidate_xlsx, sheet_name="summary")
    b_row = b[b["case"].astype(str) == "candidate"].iloc[0].to_dict()
    c_row = c[c["case"].astype(str) == "candidate"].iloc[0].to_dict()

    def _row(rec: Dict[str, object], label: str) -> Dict[str, object]:
        out = dict(rec)
        out["variant"] = label
        out.pop("case", None)
        return out

    summary = pd.DataFrame([_row(b_row, baseline_label), _row(c_row, candidate_label)])
    diff = dict(summary.iloc[1])
    diff["variant"] = "delta(candidate-baseline)"
    for k in ["cagr", "max_drawdown", "calmar", "trades", "turnover", "monthly_winrate_vs_hs300", "quarterly_winrate_vs_hs300"]:
        if k in summary.columns:
            v0 = float(summary.iloc[0].get(k, np.nan))
            v1 = float(summary.iloc[1].get(k, np.nan))
            if np.isfinite(v0) and np.isfinite(v1):
                diff[k] = float(v1 - v0)
    summary = pd.concat([summary, pd.DataFrame([diff])], ignore_index=True)

    eq_b = pd.read_excel(baseline_xlsx, sheet_name="equity_candidate")
    eq_c = pd.read_excel(candidate_xlsx, sheet_name="equity_candidate")
    sel_b = pd.read_excel(baseline_xlsx, sheet_name="sel_candidate")
    sel_c = pd.read_excel(candidate_xlsx, sheet_name="sel_candidate")
    dyn_b = pd.read_excel(baseline_xlsx, sheet_name="dynamic_params")
    dyn_c = pd.read_excel(candidate_xlsx, sheet_name="dynamic_params")
    cfg = pd.DataFrame(
        [
            ("baseline_xlsx", baseline_xlsx),
            ("candidate_xlsx", candidate_xlsx),
            ("baseline_label", baseline_label),
            ("candidate_label", candidate_label),
        ],
        columns=["key", "value"],
    )
    out = Path(out_xlsx)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="summary", index=False)
        cfg.to_excel(w, sheet_name="config", index=False)
        eq_b.to_excel(w, sheet_name="equity_baseline", index=False)
        eq_c.to_excel(w, sheet_name="equity_candidate", index=False)
        sel_b.to_excel(w, sheet_name="sel_baseline", index=False)
        sel_c.to_excel(w, sheet_name="sel_candidate", index=False)
        dyn_b.to_excel(w, sheet_name="dynamic_params_baseline", index=False)
        dyn_c.to_excel(w, sheet_name="dynamic_params_candidate", index=False)
    return str(out)


@dataclass(frozen=True)
class Row:
    version: str
    phase: str
    window: str
    bonus: float
    stale_days: int
    early_age_max: int
    late_age_min: int
    mid_weight: float
    late_weight: float
    stage_dyn_center: float
    stage_dyn_buffer_amp: int
    stage_dyn_delta_amp: float
    stage_dyn_minhold_amp: int
    stage_dyn_core_slots_amp: int
    stage_dyn_corr_threshold_amp: float
    out_xlsx: str
    cagr: float
    max_drawdown: float
    calmar: float
    trades: float


def main() -> int:
    p = argparse.ArgumentParser(description="Sweep U192 stage bias + stage dynamic params (maximize val CAGR)")
    p.add_argument("--attack-base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument(
        "--robust-base-params",
        default="归档_20260106_稳健版/params/u192_monthly_candidate50_valSelect_train2016_2021_val2022_2023_test2024_2025_robustCalmar_trainDD007_trials600_20260108.json",
    )
    p.add_argument("--robust-base-config", default="归档_20260106_稳健版/params/u192_monthly_regimeGate_best_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--market-structure", default="总量策略/data/market_structure/daily_market_structure.pkl")
    p.add_argument("--exposure-cache-dir", default="总量策略/data/cache/index_industry_exposure_u192")

    p.add_argument("--val-window", default="2022-01-01..2023-12-31")
    p.add_argument("--test-window", default="2024-01-01..2025-12-31")
    p.add_argument("--full-window", default="2022-01-01..2026-01-09")

    p.add_argument("--bonuses", default="0,0.1,0.2,0.3")
    p.add_argument("--stale-days", default="120")
    p.add_argument("--early-age-max", default="0,20")
    p.add_argument("--late-age-min", default="60,120")
    p.add_argument("--mid-weight", default="0,0.3,0.6")
    p.add_argument("--late-weight", default="0")

    p.add_argument("--dyn-centers", default="0.5")
    p.add_argument("--dyn-buffer-amp", default="0,4")
    p.add_argument("--dyn-minhold-amp", default="0,2")
    p.add_argument("--dyn-core-amp", default="0,1")
    p.add_argument("--dyn-corr-amp", default="0,0.03")
    p.add_argument("--dyn-delta-amp", default="0")

    p.add_argument("--phase", default="both", choices=["bias", "dynamic", "both"])
    p.add_argument("--out-dir", default="归档_20260106_稳健版/xlsx/market_structure_stage")
    p.add_argument("--params-out-dir", default="归档_20260106_稳健版/params/market_structure_stage")
    args = p.parse_args()

    out_dir = Path(str(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    params_out_dir = Path(str(args.params_out_dir))
    params_out_dir.mkdir(parents=True, exist_ok=True)

    val_start, val_end = _parse_window(str(args.val_window))
    test_start, test_end = _parse_window(str(args.test_window))
    full_start, full_end = _parse_window(str(args.full_window))

    bonuses = _parse_list_floats(str(args.bonuses))
    stale_days_list = _parse_list_ints(str(args.stale_days))
    early_age_list = _parse_list_ints(str(args.early_age_max))
    late_age_list = _parse_list_ints(str(args.late_age_min))
    mid_w_list = _parse_list_floats(str(args.mid_weight))
    late_w_list = _parse_list_floats(str(args.late_weight))

    dyn_centers = _parse_list_floats(str(args.dyn_centers))
    dyn_buf = _parse_list_ints(str(args.dyn_buffer_amp))
    dyn_mh = _parse_list_ints(str(args.dyn_minhold_amp))
    dyn_core = _parse_list_ints(str(args.dyn_core_amp))
    dyn_corr = _parse_list_floats(str(args.dyn_corr_amp))
    dyn_delta = _parse_list_floats(str(args.dyn_delta_amp))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    def _export_attack(
        *,
        window_tag: str,
        start: str,
        end: str,
        bonus: float,
        stale_days: int,
        early_age_max: int,
        late_age_min: int,
        mid_weight: float,
        late_weight: float,
        stage_dyn: Optional[Dict[str, object]],
    ) -> str:
        tag_parts = [
            "attack",
            window_tag,
            f"b{bonus:.2f}",
            f"st{stale_days}",
            f"e{early_age_max}",
            f"l{late_age_min}",
            f"m{mid_weight:.2f}",
            f"lw{late_weight:.2f}",
        ]
        if stage_dyn and bool(stage_dyn.get("enabled", False)):
            tag_parts += [
                "dyn",
                f"c{stage_dyn.get('center', 0.5)}",
                f"B{stage_dyn.get('buffer_amp', 0)}",
                f"MH{stage_dyn.get('minhold_amp', 0)}",
                f"CS{stage_dyn.get('core_slots_amp', 0)}",
                f"CT{stage_dyn.get('corr_threshold_amp', 0)}",
            ]
        tag = "_".join(tag_parts).replace(".", "p")
        out = str(out_dir / f"{tag}.xlsx")

        cmd = [
            "python3",
            "export_u192_monthly_regime_gate_eval.py",
            "--base-params",
            str(args.attack_base_params),
            "--trades",
            str(args.trades),
            "--processed-dir",
            str(args.processed_dir),
            "--market-structure",
            str(args.market_structure),
            "--start",
            start,
            "--end",
            end,
            "--mainline-bonus",
            str(bonus),
            "--mainline-bonus-method",
            "stage",
            "--index-exposure-cache-dir",
            str(args.exposure_cache_dir),
            "--index-exposure-max-stale-days",
            str(stale_days),
            "--stage-early-age-max",
            str(early_age_max),
            "--stage-late-age-min",
            str(late_age_min),
            "--stage-mid-weight",
            str(mid_weight),
            "--stage-late-weight",
            str(late_weight),
        ]
        if stage_dyn and bool(stage_dyn.get("enabled", False)):
            cmd += ["--stage-dynamic-enabled"]
            cmd += ["--stage-dynamic-center", str(stage_dyn.get("center", 0.5))]
            cmd += ["--stage-dynamic-buffer-amp", str(stage_dyn.get("buffer_amp", 0))]
            cmd += ["--stage-dynamic-delta-amp", str(stage_dyn.get("delta_amp", 0.0))]
            cmd += ["--stage-dynamic-minhold-amp", str(stage_dyn.get("minhold_amp", 0))]
            cmd += ["--stage-dynamic-core-slots-amp", str(stage_dyn.get("core_slots_amp", 0))]
            cmd += ["--stage-dynamic-corr-threshold-amp", str(stage_dyn.get("corr_threshold_amp", 0.0))]
        cmd += ["--out", out]
        return _run_export(cmd)

    def _export_robust(
        *,
        window_tag: str,
        start: str,
        end: str,
        bonus: float,
        stale_days: int,
        early_age_max: int,
        late_age_min: int,
        mid_weight: float,
        late_weight: float,
        stage_dyn: Optional[Dict[str, object]],
    ) -> str:
        cfg_path = params_out_dir / (
            f"regimeGate_stage_{window_tag}_b{bonus:.2f}_st{stale_days}_e{early_age_max}_l{late_age_min}"
            f"_m{mid_weight:.2f}_lw{late_weight:.2f}.json".replace(".", "p")
        )
        cfg = _build_regimegate_cfg(
            str(args.robust_base_config),
            exposure_cache_dir=str(args.exposure_cache_dir),
            exposure_max_stale_days=int(stale_days),
            bonus=float(bonus),
            stage_early_age_max=int(early_age_max),
            stage_late_age_min=int(late_age_min),
            stage_mid_weight=float(mid_weight),
            stage_late_weight=float(late_weight),
            stage_dynamic=stage_dyn,
            out_path=str(cfg_path),
        )
        tag_parts = [
            "robust",
            window_tag,
            f"b{bonus:.2f}",
            f"st{stale_days}",
            f"e{early_age_max}",
            f"l{late_age_min}",
            f"m{mid_weight:.2f}",
            f"lw{late_weight:.2f}",
        ]
        if stage_dyn and bool(stage_dyn.get("enabled", False)):
            tag_parts += [
                "dyn",
                f"c{stage_dyn.get('center', 0.5)}",
                f"B{stage_dyn.get('buffer_amp', 0)}",
                f"MH{stage_dyn.get('minhold_amp', 0)}",
                f"CS{stage_dyn.get('core_slots_amp', 0)}",
                f"CT{stage_dyn.get('corr_threshold_amp', 0)}",
            ]
        tag = "_".join(tag_parts).replace(".", "p")
        out = str(out_dir / f"{tag}.xlsx")
        cmd = [
            "python3",
            "export_u192_monthly_regime_gate_eval.py",
            "--base-params",
            str(args.robust_base_params),
            "--config-json",
            cfg,
            "--trades",
            str(args.trades),
            "--processed-dir",
            str(args.processed_dir),
            "--market-structure",
            str(args.market_structure),
            "--start",
            start,
            "--end",
            end,
            "--out",
            out,
        ]
        return _run_export(cmd)

    def _pick_best(df: pd.DataFrame) -> Dict[str, object]:
        d = df.copy()
        d = d[np.isfinite(d["cagr"].astype(float))].copy()
        if d.empty:
            raise RuntimeError("no results")
        d = d.sort_values(["cagr", "calmar"], ascending=[False, False])
        return d.iloc[0].to_dict()

    def _bias_param_dict(best: Dict[str, object]) -> Dict[str, object]:
        return {
            "bonus": float(best["bonus"]),
            "stale_days": int(best["stale_days"]),
            "early_age_max": int(best["early_age_max"]),
            "late_age_min": int(best["late_age_min"]),
            "mid_weight": float(best["mid_weight"]),
            "late_weight": float(best["late_weight"]),
        }

    all_rows: List[Row] = []
    best_bias_attack: Optional[Dict[str, object]] = None
    best_bias_robust: Optional[Dict[str, object]] = None

    # ------------------------------------------------------------
    # Phase 1: stage bias sweep
    # ------------------------------------------------------------
    if str(args.phase) in {"bias", "both"}:
        for bonus in bonuses:
            for stale_days in stale_days_list:
                for early_age_max in early_age_list:
                    for late_age_min in late_age_list:
                        for mid_weight in mid_w_list:
                            for late_weight in late_w_list:
                                stage_dyn = None

                                out_x = _export_attack(
                                    window_tag="val_2022_2023",
                                    start=val_start,
                                    end=val_end,
                                    bonus=float(bonus),
                                    stale_days=int(stale_days),
                                    early_age_max=int(early_age_max),
                                    late_age_min=int(late_age_min),
                                    mid_weight=float(mid_weight),
                                    late_weight=float(late_weight),
                                    stage_dyn=stage_dyn,
                                )
                                met = _read_candidate_metrics(out_x)
                                all_rows.append(
                                    Row(
                                        version="attack",
                                        phase="bias",
                                        window="val",
                                        bonus=float(bonus),
                                        stale_days=int(stale_days),
                                        early_age_max=int(early_age_max),
                                        late_age_min=int(late_age_min),
                                        mid_weight=float(mid_weight),
                                        late_weight=float(late_weight),
                                        stage_dyn_center=0.5,
                                        stage_dyn_buffer_amp=0,
                                        stage_dyn_delta_amp=0.0,
                                        stage_dyn_minhold_amp=0,
                                        stage_dyn_core_slots_amp=0,
                                        stage_dyn_corr_threshold_amp=0.0,
                                        out_xlsx=out_x,
                                        cagr=float(met["cagr"]),
                                        max_drawdown=float(met["max_drawdown"]),
                                        calmar=float(met["calmar"]),
                                        trades=float(met["trades"]),
                                    )
                                )

                                out_x = _export_robust(
                                    window_tag="val_2022_2023",
                                    start=val_start,
                                    end=val_end,
                                    bonus=float(bonus),
                                    stale_days=int(stale_days),
                                    early_age_max=int(early_age_max),
                                    late_age_min=int(late_age_min),
                                    mid_weight=float(mid_weight),
                                    late_weight=float(late_weight),
                                    stage_dyn=stage_dyn,
                                )
                                met = _read_candidate_metrics(out_x)
                                all_rows.append(
                                    Row(
                                        version="robust",
                                        phase="bias",
                                        window="val",
                                        bonus=float(bonus),
                                        stale_days=int(stale_days),
                                        early_age_max=int(early_age_max),
                                        late_age_min=int(late_age_min),
                                        mid_weight=float(mid_weight),
                                        late_weight=float(late_weight),
                                        stage_dyn_center=0.5,
                                        stage_dyn_buffer_amp=0,
                                        stage_dyn_delta_amp=0.0,
                                        stage_dyn_minhold_amp=0,
                                        stage_dyn_core_slots_amp=0,
                                        stage_dyn_corr_threshold_amp=0.0,
                                        out_xlsx=out_x,
                                        cagr=float(met["cagr"]),
                                        max_drawdown=float(met["max_drawdown"]),
                                        calmar=float(met["calmar"]),
                                        trades=float(met["trades"]),
                                    )
                                )

        bias_df = pd.DataFrame([r.__dict__ for r in all_rows if r.phase == "bias" and r.window == "val"])
        best_bias_attack = _pick_best(bias_df[bias_df["version"] == "attack"])
        best_bias_robust = _pick_best(bias_df[bias_df["version"] == "robust"])

        atk_best = _bias_param_dict(best_bias_attack)
        rob_best = _bias_param_dict(best_bias_robust)

        atk_full = _export_attack(window_tag="full_2022_2026", start=full_start, end=full_end, stage_dyn=None, **atk_best)
        atk_test = _export_attack(window_tag="test_2024_2025", start=test_start, end=test_end, stage_dyn=None, **atk_best)

        rob_base_full = _export_robust(window_tag="full_2022_2026_base", start=full_start, end=full_end, stage_dyn=None, **{**rob_best, "bonus": 0.0})
        rob_best_full = _export_robust(window_tag="full_2022_2026", start=full_start, end=full_end, stage_dyn=None, **rob_best)
        rob_base_test = _export_robust(window_tag="test_2024_2025_base", start=test_start, end=test_end, stage_dyn=None, **{**rob_best, "bonus": 0.0})
        rob_best_test = _export_robust(window_tag="test_2024_2025", start=test_start, end=test_end, stage_dyn=None, **rob_best)

        rob_cmp_full = str(out_dir / f"compare_robust_stage_bias_full_{ts}.xlsx")
        rob_cmp_test = str(out_dir / f"compare_robust_stage_bias_test_{ts}.xlsx")
        _merge_candidate_vs_candidate(
            baseline_xlsx=rob_base_full,
            candidate_xlsx=rob_best_full,
            out_xlsx=rob_cmp_full,
            baseline_label="robust_baseline(candidate,b=0)",
            candidate_label=f"robust_stage_bias(b={rob_best['bonus']})",
        )
        _merge_candidate_vs_candidate(
            baseline_xlsx=rob_base_test,
            candidate_xlsx=rob_best_test,
            out_xlsx=rob_cmp_test,
            baseline_label="robust_baseline(candidate,b=0)",
            candidate_label=f"robust_stage_bias(b={rob_best['bonus']})",
        )

        report_path = str(out_dir / f"sweep_stage_bias_val_{ts}.xlsx")
        cfg = pd.DataFrame(
            [
                ("val_window", str(args.val_window)),
                ("test_window", str(args.test_window)),
                ("full_window", str(args.full_window)),
                ("bonuses", str(args.bonuses)),
                ("stale_days", str(args.stale_days)),
                ("early_age_max", str(args.early_age_max)),
                ("late_age_min", str(args.late_age_min)),
                ("mid_weight", str(args.mid_weight)),
                ("late_weight", str(args.late_weight)),
                ("best_attack_full", atk_full),
                ("best_attack_test", atk_test),
                ("best_robust_compare_full", rob_cmp_full),
                ("best_robust_compare_test", rob_cmp_test),
            ],
            columns=["key", "value"],
        )
        with pd.ExcelWriter(report_path, engine="openpyxl") as w:
            cfg.to_excel(w, sheet_name="config", index=False)
            bias_df.to_excel(w, sheet_name="sweep_val", index=False)
            pd.DataFrame([best_bias_attack]).to_excel(w, sheet_name="best_attack", index=False)
            pd.DataFrame([best_bias_robust]).to_excel(w, sheet_name="best_robust", index=False)

        print("OK stage-bias")
        print(f"sweep -> {report_path}")

    # ------------------------------------------------------------
    # Phase 2: stage dynamic sweep (based on best bias)
    # ------------------------------------------------------------
    if str(args.phase) in {"dynamic", "both"}:
        if best_bias_attack is None or best_bias_robust is None:
            raise RuntimeError("phase=dynamic requires running bias sweep first (use --phase both)")

        atk_best = _bias_param_dict(best_bias_attack)
        rob_best = _bias_param_dict(best_bias_robust)

        dyn_rows: List[Row] = []
        for center in dyn_centers:
            for buf_amp in dyn_buf:
                for mh_amp in dyn_mh:
                    for core_amp in dyn_core:
                        for corr_amp in dyn_corr:
                            for delta_amp in dyn_delta:
                                stage_dyn = {
                                    "enabled": True,
                                    "center": float(center),
                                    "buffer_amp": int(buf_amp),
                                    "delta_amp": float(delta_amp),
                                    "minhold_amp": int(mh_amp),
                                    "core_slots_amp": int(core_amp),
                                    "corr_threshold_amp": float(corr_amp),
                                }

                                out_x = _export_attack(
                                    window_tag="val_2022_2023_dyn",
                                    start=val_start,
                                    end=val_end,
                                    stage_dyn=stage_dyn,
                                    **atk_best,
                                )
                                met = _read_candidate_metrics(out_x)
                                dyn_rows.append(
                                    Row(
                                        version="attack",
                                        phase="dynamic",
                                        window="val",
                                        out_xlsx=out_x,
                                        cagr=float(met["cagr"]),
                                        max_drawdown=float(met["max_drawdown"]),
                                        calmar=float(met["calmar"]),
                                        trades=float(met["trades"]),
                                        stage_dyn_center=float(center),
                                        stage_dyn_buffer_amp=int(buf_amp),
                                        stage_dyn_delta_amp=float(delta_amp),
                                        stage_dyn_minhold_amp=int(mh_amp),
                                        stage_dyn_core_slots_amp=int(core_amp),
                                        stage_dyn_corr_threshold_amp=float(corr_amp),
                                        **atk_best,
                                    )
                                )

                                out_x = _export_robust(
                                    window_tag="val_2022_2023_dyn",
                                    start=val_start,
                                    end=val_end,
                                    stage_dyn=stage_dyn,
                                    **rob_best,
                                )
                                met = _read_candidate_metrics(out_x)
                                dyn_rows.append(
                                    Row(
                                        version="robust",
                                        phase="dynamic",
                                        window="val",
                                        out_xlsx=out_x,
                                        cagr=float(met["cagr"]),
                                        max_drawdown=float(met["max_drawdown"]),
                                        calmar=float(met["calmar"]),
                                        trades=float(met["trades"]),
                                        stage_dyn_center=float(center),
                                        stage_dyn_buffer_amp=int(buf_amp),
                                        stage_dyn_delta_amp=float(delta_amp),
                                        stage_dyn_minhold_amp=int(mh_amp),
                                        stage_dyn_core_slots_amp=int(core_amp),
                                        stage_dyn_corr_threshold_amp=float(corr_amp),
                                        **rob_best,
                                    )
                                )

        dyn_df = pd.DataFrame([r.__dict__ for r in dyn_rows])
        best_dyn_attack = _pick_best(dyn_df[dyn_df["version"] == "attack"])
        best_dyn_robust = _pick_best(dyn_df[dyn_df["version"] == "robust"])

        stage_dyn_attack = {
            "enabled": True,
            "center": float(best_dyn_attack["stage_dyn_center"]),
            "buffer_amp": int(best_dyn_attack["stage_dyn_buffer_amp"]),
            "delta_amp": float(best_dyn_attack["stage_dyn_delta_amp"]),
            "minhold_amp": int(best_dyn_attack["stage_dyn_minhold_amp"]),
            "core_slots_amp": int(best_dyn_attack["stage_dyn_core_slots_amp"]),
            "corr_threshold_amp": float(best_dyn_attack["stage_dyn_corr_threshold_amp"]),
        }
        stage_dyn_robust = {
            "enabled": True,
            "center": float(best_dyn_robust["stage_dyn_center"]),
            "buffer_amp": int(best_dyn_robust["stage_dyn_buffer_amp"]),
            "delta_amp": float(best_dyn_robust["stage_dyn_delta_amp"]),
            "minhold_amp": int(best_dyn_robust["stage_dyn_minhold_amp"]),
            "core_slots_amp": int(best_dyn_robust["stage_dyn_core_slots_amp"]),
            "corr_threshold_amp": float(best_dyn_robust["stage_dyn_corr_threshold_amp"]),
        }

        atk_full = _export_attack(window_tag="full_2022_2026_dyn", start=full_start, end=full_end, stage_dyn=stage_dyn_attack, **atk_best)
        atk_test = _export_attack(window_tag="test_2024_2025_dyn", start=test_start, end=test_end, stage_dyn=stage_dyn_attack, **atk_best)

        rob_bias_full = _export_robust(window_tag="full_2022_2026_bias", start=full_start, end=full_end, stage_dyn=None, **rob_best)
        rob_dyn_full = _export_robust(window_tag="full_2022_2026_dyn", start=full_start, end=full_end, stage_dyn=stage_dyn_robust, **rob_best)
        rob_bias_test = _export_robust(window_tag="test_2024_2025_bias", start=test_start, end=test_end, stage_dyn=None, **rob_best)
        rob_dyn_test = _export_robust(window_tag="test_2024_2025_dyn", start=test_start, end=test_end, stage_dyn=stage_dyn_robust, **rob_best)

        rob_cmp_full = str(out_dir / f"compare_robust_stage_dyn_full_{ts}.xlsx")
        rob_cmp_test = str(out_dir / f"compare_robust_stage_dyn_test_{ts}.xlsx")
        _merge_candidate_vs_candidate(
            baseline_xlsx=rob_bias_full,
            candidate_xlsx=rob_dyn_full,
            out_xlsx=rob_cmp_full,
            baseline_label="robust_stage_bias(no_dyn)",
            candidate_label="robust_stage_bias+dyn",
        )
        _merge_candidate_vs_candidate(
            baseline_xlsx=rob_bias_test,
            candidate_xlsx=rob_dyn_test,
            out_xlsx=rob_cmp_test,
            baseline_label="robust_stage_bias(no_dyn)",
            candidate_label="robust_stage_bias+dyn",
        )

        report_path = str(out_dir / f"sweep_stage_dynamic_val_{ts}.xlsx")
        cfg = pd.DataFrame(
            [
                ("val_window", str(args.val_window)),
                ("test_window", str(args.test_window)),
                ("full_window", str(args.full_window)),
                ("dyn_centers", str(args.dyn_centers)),
                ("dyn_buffer_amp", str(args.dyn_buffer_amp)),
                ("dyn_minhold_amp", str(args.dyn_minhold_amp)),
                ("dyn_core_amp", str(args.dyn_core_amp)),
                ("dyn_corr_amp", str(args.dyn_corr_amp)),
                ("dyn_delta_amp", str(args.dyn_delta_amp)),
                ("best_attack_full", atk_full),
                ("best_attack_test", atk_test),
                ("best_robust_compare_full", rob_cmp_full),
                ("best_robust_compare_test", rob_cmp_test),
            ],
            columns=["key", "value"],
        )
        with pd.ExcelWriter(report_path, engine="openpyxl") as w:
            cfg.to_excel(w, sheet_name="config", index=False)
            dyn_df.to_excel(w, sheet_name="sweep_val", index=False)
            pd.DataFrame([best_dyn_attack]).to_excel(w, sheet_name="best_attack", index=False)
            pd.DataFrame([best_dyn_robust]).to_excel(w, sheet_name="best_robust", index=False)

        print("OK stage-dynamic")
        print(f"sweep -> {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
