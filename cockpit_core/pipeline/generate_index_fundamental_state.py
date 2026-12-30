#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把基本面周期状态映射到驾驶舱的行业指数，输出 index_fundamental_state.json。

用途：投资驾驶舱（技术面系统）按指数代码直接读到基本面状态，
      两套系统数据打通，但各自独立判断。

数据源：industry_deep_reports_sw1/*.md（申万一级深度报告，已含发展历程）
映射：industry_fundamental_cycle.INDEX_SECTOR_MAP（118 行业指数 → 申万行业）

用法：
  python3 cockpit_core/pipeline/generate_index_fundamental_state.py
  # 输出 data_lake/signals/index_fundamental_state.json
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cockpit_core" / "pipeline"))

from industry_fundamental_cycle import INDEX_SECTOR_MAP  # noqa: E402
from cockpit_core.utils.paths import EXPORT_DIR, SIGNALS_DIR  # noqa: E402

REPORTS_DIR = EXPORT_DIR / "industry_deep_reports_sw1"

# 阶段 → （方向标签, 颜色）
STAGE_STYLE = {
    "低谷修复期": ("复苏", "#0b7285"),
    "景气兑现期": ("景气", "#137333"),
    "扩张期": ("扩张", "#137333"),
    "见顶回落期": ("见顶", "#b9770e"),
    "亏损磨底期": ("下行", "#c0392b"),
    "底部出清期": ("底部", "#0b7285"),
    "反转期": ("反转", "#0b7285"),
    "求生期": ("危险", "#c0392b"),
    "调整期": ("调整", "#868e96"),
}


def extract(sector: str) -> dict | None:
    path = REPORTS_DIR / f"{sector}_深度分析.md"
    if not path.exists():
        return None
    md = path.read_text(encoding="utf-8")
    contradiction = re.search(r"\*\*核心矛盾\*\*：(.*)", md)
    journey = re.search(r"\*\*历程总结\*\*：(.*)", md)
    stage = ""
    if journey:
        parts = journey.group(1).split("→")
        stage = parts[-1].strip().rstrip("。").strip()
    return {
        "sector": sector,
        "contradiction": contradiction.group(1) if contradiction else "",
        "journey": journey.group(1).rstrip("。") if journey else "",
        "stage": stage,
    }


def main() -> None:
    sectors = sorted({s for _, s in INDEX_SECTOR_MAP.values()})
    states = {}
    for s in sectors:
        info = extract(s)
        if info:
            states[s] = info

    indices = {}
    for code, (name, sector) in INDEX_SECTOR_MAP.items():
        s = states.get(sector)
        if not s:
            continue
        direction, color = STAGE_STYLE.get(s["stage"], ("其他", "#868e96"))
        indices[code] = {
            "index_name": name,
            "sector": sector,
            "stage": s["stage"],
            "direction": direction,
            "color": color,
            "journey": s["journey"],
            "contradiction": s["contradiction"],
        }

    out = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sector_std": "申万一级",
        "indices": indices,
    }
    out_path = SIGNALS_DIR / "index_fundamental_state.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] 已输出 {len(indices)} 个指数的基本面状态 → {out_path}")


if __name__ == "__main__":
    main()
