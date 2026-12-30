#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交易信号变化检测与微信推送

策略：
- 比对当前信号与上次保存的信号快照
- 发现新出现的指数/股票信号时，发送微信消息
- 定时任务建议每 10 分钟运行一次

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/pipeline/alert_signal_changes.py
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cockpit_core.utils.paths import SIGNALS_DIR, META_DIR, EXPORT_DIR
from cockpit_core.utils.io import read_json, write_json


def generate_summary_image(signals: list[dict], as_of: str) -> str | None:
    """生成信息图，直接导入模块以避免系统 Python 架构不匹配"""
    try:
        from cockpit_core.web.generate_signal_summary_image import create_summary_image
        output_path = EXPORT_DIR / f"signal_summary_{datetime.now().strftime('%Y%m%d_%H%M')}.png"
        create_summary_image(signals, output_path, as_of)
        return str(output_path)
    except Exception as e:
        print(f"[警告] 生成信息图异常: {e}", file=sys.stderr)
        return None


def signal_key(row: dict) -> str:
    """信号唯一键：类型 + 代码 + 策略 + 日期"""
    code = row.get("index_code") or row.get("code")
    strategy = row.get("strategy") or row.get("signals")
    date = row.get("trade_date") or row.get("date")
    return f"{row.get('kind', 'unknown')}|{code}|{strategy}|{date}"


def load_current_signals() -> list[dict]:
    """加载当前所有信号"""
    signals = []

    # 指数信号
    idx_path = SIGNALS_DIR / "latest_index_signals.parquet"
    if idx_path.exists():
        df = pd.read_parquet(idx_path)
        for _, row in df.iterrows():
            signals.append({
                "kind": "index",
                "date": str(row.get("trade_date", "")),
                "code": str(row.get("index_code", "")),
                "name": str(row.get("index_name", "")),
                "strategy": str(row.get("strategy", "")),
                "close": row.get("close"),
                "pct_change": row.get("pct_change"),
            })

    # 股票信号
    stock_path = SIGNALS_DIR / "latest_stock_signals.parquet"
    if stock_path.exists():
        df = pd.read_parquet(stock_path)
        for _, row in df.iterrows():
            signals.append({
                "kind": "stock",
                "date": str(row.get("date", "")),
                "code": str(row.get("code", "")),
                "name": str(row.get("name", "")),
                "strategy": str(row.get("signals", "")),
                "close": row.get("close"),
                "pct_change": row.get("pct_change"),
            })

    return signals


def detect_new_signals(current: list[dict], previous: list[dict]) -> list[dict]:
    """检测新出现的信号"""
    prev_keys = {signal_key(s) for s in previous}
    new = [s for s in current if signal_key(s) not in prev_keys]
    return new


def format_summary(signals: list[dict], as_of: str) -> str:
    """格式化收盘汇总消息"""
    if not signals:
        return f"[信号汇总] {as_of} 暂无交易信号"

    lines = [f"[信号汇总] {as_of}"]

    # 市场流动性指标
    try:
        from cockpit_core.utils.market_liquidity import get_latest_state, format_market_liquidity_summary
        liquidity = get_latest_state()
        if liquidity.ok:
            lines.append("\n" + format_market_liquidity_summary(liquidity))
    except Exception as e:
        lines.append(f"\n[市场流动性] 获取失败: {e}")

    index_signals = [s for s in signals if s["kind"] == "index"]
    stock_signals = [s for s in signals if s["kind"] == "stock"]

    if index_signals:
        from collections import Counter
        strategies = Counter(s["strategy"] for s in index_signals)
        lines.append(f"\n指数策略: {len(index_signals)}个")
        for strategy, cnt in strategies.most_common():
            lines.append(f"  • {strategy}: {cnt}")
        # 显示涨幅最大的 5 个
        top = sorted(index_signals, key=lambda x: abs(x.get('pct_change', 0) or 0), reverse=True)[:5]
        lines.append("  最活跃:")
        for s in top:
            pct = f"{s['pct_change']:+.2f}%" if pd.notna(s.get('pct_change')) else "-"
            lines.append(f"    {s['name']}({s['code']}) {pct}")

    if stock_signals:
        lines.append(f"\n自选股策略: {len(stock_signals)}只")
        for s in stock_signals:
            pct = f"{s['pct_change']:+.2f}%" if pd.notna(s.get('pct_change')) else "-"
            lines.append(f"  • {s['name']}({s['code']}) [{s['strategy']}] {pct}")

    lines.append(f"\n查看详情: dashboard.html")
    return "\n".join(lines)


def save_snapshot(signals: list[dict]):
    """保存当前信号快照"""
    snapshot_path = META_DIR / "signal_alert_snapshot.json"
    snapshot = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "signals": signals,
    }
    write_json(snapshot, snapshot_path)


def load_snapshot() -> list[dict]:
    """加载上次信号快照"""
    snapshot_path = META_DIR / "signal_alert_snapshot.json"
    if not snapshot_path.exists():
        return []
    try:
        data = read_json(snapshot_path)
        return data.get("signals", [])
    except Exception:
        return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="仅打印消息，不保存快照")
    parser.add_argument("--force", action="store_true", help="强制视为新信号（用于测试）")
    parser.add_argument("--json-output", action="store_true", help="输出 JSON 格式供 cronjob 解析")
    parser.add_argument("--summary", action="store_true", help="收盘汇总模式：输出当前所有信号，不与历史快照对比")
    args = parser.parse_args()

    current = load_current_signals()

    if args.summary:
        new_signals = current
        previous = []  # 汇总模式不保存快照
    else:
        previous = [] if args.force else load_snapshot()
        new_signals = detect_new_signals(current, previous)

    as_of = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = format_summary(new_signals, as_of)

    image_path = None
    if args.summary or new_signals:
        image_path = generate_summary_image(new_signals, as_of)

    print(f"[信号检测] 总信号数: {len(current)}, {'汇总' if args.summary else '新信号'}: {len(new_signals)}, 时间: {as_of}")

    if args.json_output:
        output = {
            "should_alert": True if args.summary else bool(new_signals),
            "new_count": len(new_signals),
            "as_of": as_of,
            "message": message,
            "image_path": image_path,
        }
        print(json.dumps(output, ensure_ascii=False))
    elif message:
        print(message)
        if image_path:
            print(f"[信息图] {image_path}")

    if not args.dry_run and not args.summary:
        save_snapshot(current)


if __name__ == "__main__":
    main()
