"""
Sweep "mainline exposure soft-bias" hyperparams for:
- Attack version (base-params = u192_monthly_attack_*)
- Robust version (config-json = u192_monthly_regimeGate_best_*)

It runs export_u192_monthly_regime_gate_eval.py repeatedly on a VAL window and picks
the best combo by Calmar (default). Then it exports final reports on FULL and TEST windows.

Outputs:
- Sweep results xlsx (VAL metrics + chosen best)
- Final eval xlsx for Attack (baseline vs candidate)
- Final merged compare xlsx for Robust (baseline=regimeGate w/ bonus=0 vs candidate=bonus>0)
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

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
    # parse "OK -> path"
    for line in (proc.stdout or "").splitlines()[::-1]:
        if "OK ->" in line:
            return line.split("OK ->", 1)[1].strip()
    raise RuntimeError(f"export succeeded but output path not found\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")


def _read_summary(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="summary")
    if df is None or df.empty:
        raise RuntimeError(f"empty summary: {path}")
    return df


def _build_regimegate_cfg(
    base_cfg_path: str,
    *,
    bonus: float,
    stale_days: int,
    exposure_cache_dir: str,
    out_path: str,
) -> str:
    obj = json.loads(Path(base_cfg_path).read_text(encoding="utf-8"))
    obj = dict(obj)
    obj["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    obj["name"] = f"{obj.get('name','U192')}-行业暴露主线软偏置(bonus={bonus},stale={stale_days})"
    obj["mainline_bonus"] = {
        "enabled": bool(float(bonus) > 0),
        "active_regimes": ["spring", "summer"],
        "bonus": float(bonus),
        "method": "exposure",
    }
    obj["index_exposure"] = {
        "method": "exposure",
        "cache_dir": str(exposure_cache_dir),
        "max_stale_days": int(stale_days),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(out)


def _merge_two_candidate_excels(
    *,
    baseline_xlsx: str,
    candidate_xlsx: str,
    out_xlsx: str,
    baseline_label: str,
    candidate_label: str,
) -> str:
    base_sum = pd.read_excel(baseline_xlsx, sheet_name="summary")
    cand_sum = pd.read_excel(candidate_xlsx, sheet_name="summary")
    # export_u192_monthly_regime_gate_eval.py uses 'case' column
    if "case" not in base_sum.columns or "case" not in cand_sum.columns:
        raise RuntimeError("unexpected summary schema (missing 'case')")
    b_row = base_sum[base_sum["case"].astype(str) == "candidate"].iloc[0].to_dict()
    c_row = cand_sum[cand_sum["case"].astype(str) == "candidate"].iloc[0].to_dict()

    def _row(rec: Dict[str, object], label: str) -> Dict[str, object]:
        out = dict(rec)
        out["variant"] = label
        out.pop("case", None)
        return out

    summary = pd.DataFrame([_row(b_row, baseline_label), _row(c_row, candidate_label)])
    if {"cagr", "max_drawdown", "calmar", "trades"}.issubset(set(summary.columns)):
        diff = dict(summary.iloc[1])
        diff["variant"] = "delta(candidate-baseline)"
        for k in ["cagr", "max_drawdown", "calmar", "trades", "turnover", "monthly_winrate_vs_hs300", "quarterly_winrate_vs_hs300"]:
            if k in summary.columns and np.isfinite(float(summary.iloc[0].get(k, np.nan))) and np.isfinite(float(summary.iloc[1].get(k, np.nan))):
                diff[k] = float(summary.iloc[1][k]) - float(summary.iloc[0][k])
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
class SweepResult:
    version: str
    window: str
    bonus: float
    stale_days: int
    out_xlsx: str
    candidate_calmar: float
    candidate_cagr: float
    candidate_max_dd: float
    candidate_trades: int


def main() -> int:
    p = argparse.ArgumentParser(description="Sweep U192 exposure-based mainline bonus for attack+robust versions")
    p.add_argument("--attack-base-params", default="归档_20260106_稳健版/params/u192_monthly_attack_core1_corr098_fee1bp.json")
    p.add_argument("--robust-base-params", default="归档_20260106_稳健版/params/u192_monthly_candidate50_valSelect_train2016_2021_val2022_2023_test2024_2025_robustCalmar_trainDD007_trials600_20260108.json")
    p.add_argument("--robust-base-config", default="归档_20260106_稳健版/params/u192_monthly_regimeGate_best_fee1bp.json")
    p.add_argument("--trades", default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx")
    p.add_argument("--processed-dir", default="指数策略/processed_data")
    p.add_argument("--market-structure", default="总量策略/data/market_structure/daily_market_structure.pkl")
    p.add_argument("--exposure-cache-dir", default="总量策略/data/cache/index_industry_exposure_u192")
    p.add_argument("--bonuses", default="0,0.05,0.1,0.2,0.3")
    p.add_argument("--stale-days", default="30,60,120")
    p.add_argument("--val-window", default="2022-01-01..2023-12-31")
    p.add_argument("--test-window", default="2024-01-01..2025-12-31")
    p.add_argument("--full-window", default="2022-01-01..2026-01-09")
    p.add_argument("--out-dir", default="归档_20260106_稳健版/xlsx/exposure_bias_sweep")
    p.add_argument("--params-out-dir", default="归档_20260106_稳健版/params/exposure_bias")
    args = p.parse_args()

    out_dir = Path(str(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    params_out_dir = Path(str(args.params_out_dir))
    params_out_dir.mkdir(parents=True, exist_ok=True)

    bonuses = _parse_list_floats(str(args.bonuses))
    stale_days_list = _parse_list_ints(str(args.stale_days))
    val_start, val_end = _parse_window(str(args.val_window))
    test_start, test_end = _parse_window(str(args.test_window))
    full_start, full_end = _parse_window(str(args.full_window))

    sweep_rows: List[SweepResult] = []

    def _export_attack(window_name: str, start: str, end: str, bonus: float, stale_days: int) -> str:
        tag = f"attack_val_{window_name}_b{bonus:.2f}_stale{stale_days}".replace(".", "p")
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
            "exposure",
            "--index-exposure-cache-dir",
            str(args.exposure_cache_dir),
            "--index-exposure-max-stale-days",
            str(stale_days),
            "--out",
            out,
        ]
        return _run_export(cmd)

    def _export_robust(window_name: str, start: str, end: str, bonus: float, stale_days: int) -> str:
        cfg_path = params_out_dir / f"u192_monthly_regimeGate_exposureBonus_b{bonus:.2f}_stale{stale_days}.json".replace(".", "p")
        cfg = _build_regimegate_cfg(
            str(args.robust_base_config),
            bonus=float(bonus),
            stale_days=int(stale_days),
            exposure_cache_dir=str(args.exposure_cache_dir),
            out_path=str(cfg_path),
        )
        tag = f"robust_{window_name}_b{bonus:.2f}_stale{stale_days}".replace(".", "p")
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

    # 1) Sweep on VAL window
    for bonus in bonuses:
        for stale_days in stale_days_list:
            # attack
            out_xlsx = _export_attack("2022_2023", val_start, val_end, bonus, stale_days)
            s = _read_summary(out_xlsx)
            cand = s[s["case"].astype(str) == "candidate"].iloc[0].to_dict()
            sweep_rows.append(
                SweepResult(
                    version="attack",
                    window="val",
                    bonus=float(bonus),
                    stale_days=int(stale_days),
                    out_xlsx=out_xlsx,
                    candidate_calmar=float(cand.get("calmar", np.nan)),
                    candidate_cagr=float(cand.get("cagr", np.nan)),
                    candidate_max_dd=float(cand.get("max_drawdown", np.nan)),
                    candidate_trades=int(cand.get("trades", 0)),
                )
            )

            # robust
            out_xlsx = _export_robust("2022_2023", val_start, val_end, bonus, stale_days)
            s = _read_summary(out_xlsx)
            cand = s[s["case"].astype(str) == "candidate"].iloc[0].to_dict()
            sweep_rows.append(
                SweepResult(
                    version="robust",
                    window="val",
                    bonus=float(bonus),
                    stale_days=int(stale_days),
                    out_xlsx=out_xlsx,
                    candidate_calmar=float(cand.get("calmar", np.nan)),
                    candidate_cagr=float(cand.get("cagr", np.nan)),
                    candidate_max_dd=float(cand.get("max_drawdown", np.nan)),
                    candidate_trades=int(cand.get("trades", 0)),
                )
            )

    sweep_df = pd.DataFrame([r.__dict__ for r in sweep_rows])
    sweep_df = sweep_df.sort_values(["version", "candidate_calmar", "candidate_cagr"], ascending=[True, False, False]).reset_index(drop=True)

    def _pick_best(ver: str) -> Dict[str, object]:
        d = sweep_df[sweep_df["version"] == ver].copy()
        d = d[np.isfinite(d["candidate_calmar"].astype(float))].copy()
        if d.empty:
            raise RuntimeError(f"no sweep results for {ver}")
        best = d.sort_values(["candidate_calmar", "candidate_cagr"], ascending=[False, False]).iloc[0].to_dict()
        return best

    best_attack = _pick_best("attack")
    best_robust = _pick_best("robust")

    # 2) Export final reports on FULL and TEST windows
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Attack: baseline vs candidate is within one excel
    attack_full = _export_attack("full_2022_2026", full_start, full_end, float(best_attack["bonus"]), int(best_attack["stale_days"]))
    attack_test = _export_attack("test_2024_2025", test_start, test_end, float(best_attack["bonus"]), int(best_attack["stale_days"]))

    # Robust: need two exports then merge candidate-vs-candidate
    robust_base_full = _export_robust("full_2022_2026", full_start, full_end, 0.0, int(best_robust["stale_days"]))
    robust_best_full = _export_robust("full_2022_2026", full_start, full_end, float(best_robust["bonus"]), int(best_robust["stale_days"]))
    robust_base_test = _export_robust("test_2024_2025", test_start, test_end, 0.0, int(best_robust["stale_days"]))
    robust_best_test = _export_robust("test_2024_2025", test_start, test_end, float(best_robust["bonus"]), int(best_robust["stale_days"]))

    robust_compare_full = str(out_dir / f"compare_robust_candidate_vs_exposureBias_full_{ts}.xlsx")
    robust_compare_test = str(out_dir / f"compare_robust_candidate_vs_exposureBias_test_{ts}.xlsx")
    _merge_two_candidate_excels(
        baseline_xlsx=robust_base_full,
        candidate_xlsx=robust_best_full,
        out_xlsx=robust_compare_full,
        baseline_label="robust_baseline(no_bonus)",
        candidate_label=f"robust_exposureBias(bonus={best_robust['bonus']},stale={best_robust['stale_days']})",
    )
    _merge_two_candidate_excels(
        baseline_xlsx=robust_base_test,
        candidate_xlsx=robust_best_test,
        out_xlsx=robust_compare_test,
        baseline_label="robust_baseline(no_bonus)",
        candidate_label=f"robust_exposureBias(bonus={best_robust['bonus']},stale={best_robust['stale_days']})",
    )

    # 3) Write sweep report
    report_path = str(out_dir / f"sweep_mainline_exposure_bias_val_{ts}.xlsx")
    cfg = pd.DataFrame(
        [
            ("val_window", str(args.val_window)),
            ("test_window", str(args.test_window)),
            ("full_window", str(args.full_window)),
            ("bonuses", str(args.bonuses)),
            ("stale_days", str(args.stale_days)),
            ("attack_full_best", attack_full),
            ("attack_test_best", attack_test),
            ("robust_compare_full_best", robust_compare_full),
            ("robust_compare_test_best", robust_compare_test),
            ("best_attack_bonus", best_attack["bonus"]),
            ("best_attack_stale_days", best_attack["stale_days"]),
            ("best_robust_bonus", best_robust["bonus"]),
            ("best_robust_stale_days", best_robust["stale_days"]),
        ],
        columns=["key", "value"],
    )
    with pd.ExcelWriter(report_path, engine="openpyxl") as w:
        cfg.to_excel(w, sheet_name="config", index=False)
        sweep_df.to_excel(w, sheet_name="sweep_val", index=False)
        pd.DataFrame([best_attack]).to_excel(w, sheet_name="best_attack", index=False)
        pd.DataFrame([best_robust]).to_excel(w, sheet_name="best_robust", index=False)

    print("OK")
    print(f"sweep_report -> {report_path}")
    print(f"attack_full_best -> {attack_full}")
    print(f"attack_test_best -> {attack_test}")
    print(f"robust_compare_full_best -> {robust_compare_full}")
    print(f"robust_compare_test_best -> {robust_compare_test}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

