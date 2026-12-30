#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
市场流动性状态变化监控与预警

监测以下信号事件，发生时输出预警信息：
1. 绝对冬季 → 非冬季（冬季结束）
2. 罗盘状态转变（0→1, 0→2, 1→2 等）
3. TLR 突破极值（<20% 或 >70%）
4. MACD 金叉/死叉

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/pipeline/market_liquidity_alert.py --dry-run
    .venv/bin/python cockpit_core/pipeline/market_liquidity_alert.py --json-output
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cockpit_core.utils.market_liquidity import get_latest_state, format_market_liquidity_summary
from cockpit_core.utils.paths import META_DIR
from cockpit_core.utils.io import read_json, write_json


def snapshot_path() -> Path:
    return META_DIR / "market_liquidity_snapshot.json"


def load_previous_state() -> dict:
    p = snapshot_path()
    if not p.exists():
        return {}
    try:
        data = read_json(p)
        return data.get("state", {})
    except Exception:
        return {}


def save_current_state(state: dict):
    META_DIR.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "state": state,
    }
    write_json(snapshot, snapshot_path())


def detect_events(current: dict, previous: dict) -> list[dict]:
    """检测状态变化事件"""
    events = []
    if not previous:
        return events

    # 1. 冬季结束
    if previous.get("winter") == -1 and current.get("winter") == 0:
        events.append({
            "type": "winter_end",
            "level": "high",
            "title": "绝对冬季结束",
            "message": "市场流动性退出绝对冬季，策略从防御转向渐进布局"
        })

    # 2. 罗盘状态转变
    prev_compass = previous.get("compass")
    curr_compass = current.get("compass")
    if prev_compass != curr_compass and curr_compass is not None:
        labels = {0: "防守", 1: "尝试", 2: "进攻"}
        level = "high" if curr_compass == 2 else ("medium" if curr_compass == 1 else "low")
        events.append({
            "type": "compass_change",
            "level": level,
            "title": f"罗盘转变: {labels.get(prev_compass, str(prev_compass))} → {labels.get(curr_compass, str(curr_compass))}",
            "message": f"市场状态从 {labels.get(prev_compass, '-')} 转为 {labels.get(curr_compass, '-')}",
        })

    # 3. TLR 极值
    prev_tlr = previous.get("tlr")
    curr_tlr = current.get("tlr")
    if curr_tlr is not None:
        if prev_tlr is None or prev_tlr >= 20:
            if curr_tlr < 20:
                events.append({
                    "type": "tlr_extreme_low",
                    "level": "high",
                    "title": "TLR 进入极度低位",
                    "message": f"TLR 跌至 {curr_tlr:.2f}%，策略上倾向布局",
                })
        if prev_tlr is None or prev_tlr <= 70:
            if curr_tlr > 70:
                events.append({
                    "type": "tlr_extreme_high",
                    "level": "high",
                    "title": "TLR 进入极度高位",
                    "message": f"TLR 升至 {curr_tlr:.2f}%，策略上保持防御",
                })

    # 4. MACD 信号变化
    prev_macd = previous.get("macd_signal")
    curr_macd = current.get("macd_signal")
    if prev_macd != curr_macd and curr_macd is not None:
        level = "high" if curr_macd == "金叉" else "medium"
        events.append({
            "type": "macd_signal_change",
            "level": level,
            "title": f"MACD {prev_macd} → {curr_macd}",
            "message": f"MACD 信号从 {prev_macd or '-'} 转为 {curr_macd}",
        })

    return events


def format_alert_message(events: list[dict], state: dict, as_of: str) -> str:
    if not events:
        return ""
    lines = [f"[市场流动性预警] {as_of}"]
    for ev in events:
        lines.append(f"\n{ev['title']} [{ev['level']}]")
        lines.append(f"  {ev['message']}")
    # 附带当前状态
    lines.append("\n当前状态:")
    tlr = state.get('tlr')
    kama = state.get('kama')
    lines.append(f"  TLR: {tlr:.2f}%  KAMA: {kama:.2f}%  罗盘: {state.get('compass_label', '-')}")
    lines.append(f"  绝对冬季: {state.get('winter_label', '-')}  MACD: {state.get('macd_signal', '-')}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="仅打印，不保存快照")
    parser.add_argument("--json-output", action="store_true", help="输出 JSON")
    parser.add_argument("--force", action="store_true", help="强制输出当前状态（用于测试）")
    args = parser.parse_args()

    current_state = get_latest_state()
    if not current_state.ok:
        result = {"ok": False, "error": current_state.error}
        print(json.dumps(result, ensure_ascii=False) if args.json_output else f"[错误] {current_state.error}")
        return

    state_dict = current_state.to_dict()
    previous_state = {} if args.force else load_previous_state()
    events = detect_events(state_dict, previous_state)
    as_of = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = format_alert_message(events, state_dict, as_of)

    result = {
        "ok": True,
        "should_alert": bool(events) or args.force,
        "events": events,
        "as_of": as_of,
        "message": message if events else format_market_liquidity_summary(current_state),
        "state": state_dict,
    }

    if not args.dry_run:
        save_current_state(state_dict)

    if args.json_output:
        print(json.dumps(result, ensure_ascii=False))
    else:
        if events:
            print(message)
        else:
            print(f"[市场流动性] {as_of} 无新事件")
            print(format_market_liquidity_summary(current_state))


if __name__ == "__main__":
    main()
