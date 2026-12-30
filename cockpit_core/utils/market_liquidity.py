#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
投资驾驶舱 - 市场流动性指标接口

读取 /Users/xuefengyuan/WorkBuddy/Claw/market_indicators.py 输出的指标数据，
为驾驶舱的信号汇总、信息图、策略规则提供统一接口。
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# market_indicators.py 路径
MARKET_INDICATORS_SCRIPT = Path.home() / "WorkBuddy" / "Claw" / "market_indicators.py"
# 使用与 market_indicators.py 相同的 venv（带 pandas 的环境）
PYTHON_EXE = Path.home() / "Downloads" / "TradeSystem_macOS_AppleSilicon_WithData_OfflineDeps_20260119" / ".venv" / "bin" / "python"


@dataclass(frozen=True)
class MarketLiquidityState:
    """市场流动性状态结构"""
    date: str
    tlr: Optional[float] = None
    kama: Optional[float] = None
    tlr_kama_diff: Optional[float] = None
    dif: Optional[float] = None
    dea: Optional[float] = None
    hist: Optional[float] = None
    macd_signal: Optional[str] = None
    compass: Optional[int] = None
    compass_label: Optional[str] = None
    winter: Optional[int] = None
    winter_label: Optional[str] = None
    market_state: Optional[str] = None
    tlr_zone: Optional[str] = None
    trend_count: Optional[float] = None
    new_high_250: Optional[float] = None
    limit_up: Optional[float] = None
    limit_down: Optional[float] = None
    top10_amount: Optional[float] = None
    ok: bool = True
    error: Optional[str] = None

    @property
    def is_winter(self) -> bool:
        return self.winter == -1

    @property
    def is_offensive(self) -> bool:
        return self.compass == 2

    @property
    def is_attempting(self) -> bool:
        return self.compass == 1

    @property
    def is_defensive(self) -> bool:
        return self.compass == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "tlr": self.tlr,
            "kama": self.kama,
            "tlr_kama_diff": self.tlr_kama_diff,
            "dif": self.dif,
            "dea": self.dea,
            "hist": self.hist,
            "macd_signal": self.macd_signal,
            "compass": self.compass,
            "compass_label": self.compass_label,
            "winter": self.winter,
            "winter_label": self.winter_label,
            "market_state": self.market_state,
            "tlr_zone": self.tlr_zone,
            "trend_count": self.trend_count,
            "new_high_250": self.new_high_250,
            "limit_up": self.limit_up,
            "limit_down": self.limit_down,
            "top10_amount": self.top10_amount,
        }

    def strategy_hint(self) -> str:
        """基于当前状态给出策略提示"""
        if self.is_winter:
            if self.macd_signal == "金叉":
                return "绝对冬季 + 流动性微弱回暖：保持防守，等待冬季结束"
            return "绝对冬季：保持防御，优选低波动/高股息资产"
        if self.is_offensive:
            return "进攻状态：趋势追溯、按策略执行"
        if self.is_attempting:
            return "尝试状态：轻仓试探，密切关注是否转进攻"
        return "防守状态：保持低仓位，等待明确信号"


def _detect_python() -> Path:
    """检测可用的 Python 路径"""
    if PYTHON_EXE.exists():
        return PYTHON_EXE
    # fallback 到系统 python3
    return Path(sys.executable)


def get_latest_state() -> MarketLiquidityState:
    """获取最新市场流动性状态"""
    if not MARKET_INDICATORS_SCRIPT.exists():
        return MarketLiquidityState(
            date=datetime.now().strftime("%Y-%m-%d"),
            ok=False,
            error=f"缺少指标脚本: {MARKET_INDICATORS_SCRIPT}"
        )

    python = _detect_python()
    try:
        proc = subprocess.run(
            [str(python), str(MARKET_INDICATORS_SCRIPT), "--raw"],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=str(MARKET_INDICATORS_SCRIPT.parent),
        )
        if proc.returncode != 0:
            return MarketLiquidityState(
                date=datetime.now().strftime("%Y-%m-%d"),
                ok=False,
                error=f"运行失败: {proc.stderr[:200]}"
            )
        data = json.loads(proc.stdout)
        return MarketLiquidityState(
            date=data.get("date", datetime.now().strftime("%Y-%m-%d")),
            tlr=data.get("tlr"),
            kama=data.get("kama"),
            tlr_kama_diff=data.get("tlr_kama_diff"),
            dif=data.get("dif"),
            dea=data.get("dea"),
            hist=data.get("hist"),
            macd_signal=data.get("macd_signal"),
            compass=data.get("compass"),
            compass_label=data.get("compass_label"),
            winter=data.get("winter"),
            winter_label=data.get("winter_label"),
            market_state=data.get("market_state"),
            tlr_zone=data.get("tlr_zone"),
            trend_count=data.get("trend_count"),
            new_high_250=data.get("new_high_250"),
            limit_up=data.get("limit_up"),
            limit_down=data.get("limit_down"),
            top10_amount=data.get("top10_amount"),
        )
    except Exception as e:
        return MarketLiquidityState(
            date=datetime.now().strftime("%Y-%m-%d"),
            ok=False,
            error=str(e)
        )


def get_time_series(days: int = 60) -> list[dict]:
    """获取最近N天的流动性指标时间序列，用于驾驶舱图表展示。

    调用 market_indicators.py --days N --raw 获取数据。
    """
    if not MARKET_INDICATORS_SCRIPT.exists():
        return []

    python = _detect_python()
    try:
        proc = subprocess.run(
            [str(python), str(MARKET_INDICATORS_SCRIPT), "--days", str(days)],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=str(MARKET_INDICATORS_SCRIPT.parent),
        )
        if proc.returncode != 0:
            return []
        return json.loads(proc.stdout)
    except Exception:
        return []


def _fmt(v, spec=""):
    """安全格式化可选数值，None 返回 '-'"""
    if v is None:
        return "-"
    if spec:
        return format(v, spec)
    return str(v)


def format_market_liquidity_summary(state: MarketLiquidityState) -> str:
    """格式化流动性指标汇总文本"""
    if not state.ok:
        return f"[市场流动性] 获取失败: {state.error}"

    lines = [
        f"[市场流动性] {state.date}",
        f"  TLR: {_fmt(state.tlr, '.2f')}% [{_fmt(state.tlr_zone)}]  KAMA: {_fmt(state.kama, '.2f')}%  差值: {_fmt(state.tlr_kama_diff, '+.2f')}",
        f"  MACD: {_fmt(state.macd_signal)}  DIF: {_fmt(state.dif, '.4f')}  DEA: {_fmt(state.dea, '.4f')}  Hist: {_fmt(state.hist, '.4f')}",
        f"  罗盘: {_fmt(state.compass_label)}  绝对冬季: {_fmt(state.winter_label)}  综合状态: {_fmt(state.market_state)}",
        f"  辅助: 趋势个股={_fmt(state.trend_count, '.0f')} 新高={_fmt(state.new_high_250, '.0f')} 涨停={_fmt(state.limit_up, '.0f')} 跌停={_fmt(state.limit_down, '.0f')} top10={_fmt(state.top10_amount, '.2f')}%",
        f"  策略: {state.strategy_hint()}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    state = get_latest_state()
    print(format_market_liquidity_summary(state))
    print("\nJSON:")
    print(json.dumps(state.to_dict(), ensure_ascii=False, indent=2))
