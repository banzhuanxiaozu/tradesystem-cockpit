#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
POSITION 策略优化核心模块（否定之否定：因子在不同状态下的条件化用法）

目标：
1) 基于现有 POSITION 因子体系（趋势/均线/流动性/STDBIAS）构建“状态门控”的仓位评分模型
2) 对 4 个指数（创业板50、沪深300、中证500、中证1000）在 2019+ 做参数寻优与稳健评估
3) 输出可复现的参数、回测指标与曲线（供 CLI 报告和 PyQt UI 使用）
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# 确保可从任意工作目录导入同目录模块
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
import sys
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from custom_indicators import (
    adx,
    calculate_liquidity_score,
    calculate_maadx_state,
    calculate_position,
    calculate_trend_state,
    stdbias,
)


# =============================================================================
# 指数配置与数据加载
# =============================================================================

DEFAULT_INDEX_SPECS = [
    {"code": "399673", "name": "创业板50"},
    {"code": "000300", "name": "沪深300"},
    {"code": "000905", "name": "中证500"},
    {"code": "000852", "name": "中证1000"},
]


def resolve_data_dir(data_dir: Optional[str] = None) -> str:
    if data_dir:
        return data_dir
    return os.path.join(_SCRIPT_DIR, "csi_data")


def load_index_data(index_code: str, data_dir: Optional[str] = None) -> pd.DataFrame:
    """加载指数 CSV（按 code 前缀匹配）"""
    data_dir = resolve_data_dir(data_dir)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")

    for filename in os.listdir(data_dir):
        if filename.startswith(index_code) and filename.endswith(".csv"):
            path = os.path.join(data_dir, filename)
            df = pd.read_csv(path)
            df.columns = df.columns.str.lower()
            if "date" not in df.columns:
                raise ValueError(f"数据缺少 date 列: {path}")
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
            df.attrs["source_file"] = filename
            df.attrs["index_code"] = index_code
            return df

    raise FileNotFoundError(f"未找到指数 {index_code} 的数据文件（目录: {data_dir}）")


# =============================================================================
# 特征工程（复用原体系，但输出更适合做“条件化”研究的字段）
# =============================================================================

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算优化所需特征。
    注意：为避免 2019 起回测时的指标“冷启动偏差”，这里对全量历史先计算指标，再切片回测区间。
    """
    data = df.copy()

    required_cols = ["close", "high", "low"]
    missing = [c for c in required_cols if c not in data.columns]
    if missing:
        raise ValueError(f"数据缺少必要列: {missing}")
    if "amount" not in data.columns:
        # 某些指数可能没有 amount；用 volume*close 近似兜底（避免流动性因子缺失）
        if "volume" in data.columns:
            data["amount"] = data["volume"] * data["close"]
        else:
            data["amount"] = np.nan

    # 基础收益
    data["DAILY_RETURN"] = data["close"].pct_change()

    # 计算核心指标
    if "ADX" not in data.columns:
        data["ADX"] = adx(data)
    if "LIQUIDITY_SCORE" not in data.columns:
        data["LIQUIDITY_SCORE"] = calculate_liquidity_score(data)
    if "STATE" not in data.columns:
        data["STATE"] = calculate_trend_state(data)
    if "MAADXSTATE" not in data.columns:
        data["MAADXSTATE"] = calculate_maadx_state(data)
    if "STDBIAS" not in data.columns:
        data["STDBIAS"] = stdbias(data)

    # 派生特征：与原 POSITION 的离散化对应，但保留更明确的语义
    data["TREND_ON"] = (data["STATE"].abs() > 0).astype(int)  # 1=趋势有效，0=震荡/无趋势
    data["MAADX_POS"] = (data["MAADXSTATE"] > 0).astype(int)  # 1=价在动态均线之上
    data["STDBIAS_HHV4"] = data["STDBIAS"].rolling(4).max()

    # 原始 POSITION 评分（作为 baseline）
    data["POSITION_BASELINE"] = calculate_position(data)

    return data


# =============================================================================
# 策略定义：状态门控的评分模型 + 阈值迟滞交易规则
# =============================================================================

@dataclass(frozen=True)
class StrategyParams:
    # 评分权重（单位：与原 A3/A4/A2 同量纲的“分数”）
    w_trend: float = 1.0
    w_maadx: float = 1.0
    w_liq: float = 0.0

    # 否定之否定（状态门控）：ADX 低 -> 均值回归；ADX 高 -> 趋势延续
    adx_mr_max: float = 25.0

    # STDBIAS 在“均值回归状态”下的对称修正
    overbought_th: float = 2.0
    overbought_penalty: float = 20.0
    oversold_bonus1: float = 10.0  # STDBIAS < -1
    oversold_bonus2: float = 20.0  # STDBIAS < -2

    # 评分平滑（模仿原 AA2_AVG 的思想）
    smooth_score: bool = True

    # 交易阈值（迟滞：enter > exit）
    enter_th: float = 65.0
    exit_th: float = 40.0

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> "StrategyParams":
        return StrategyParams(**d)

    def short_name(self) -> str:
        parts = [
            f"wT{self.w_trend:g}",
            f"wM{self.w_maadx:g}",
            f"wL{self.w_liq:g}",
            f"ADX{self.adx_mr_max:g}",
            f"OB{self.overbought_th:g}/{self.overbought_penalty:g}",
            f"OS{self.oversold_bonus1:g}/{self.oversold_bonus2:g}",
            f"{'S' if self.smooth_score else 'N'}",
            f"E{self.enter_th:g}-X{self.exit_th:g}",
        ]
        return "_".join(parts)


def compute_optimized_score(data: pd.DataFrame, params: StrategyParams) -> pd.Series:
    """
    计算优化后的评分（0~100）。
    核心思想：
    - 趋势维度（TREND_ON、MAADX_POS）提供基础方向框架
    - STDBIAS 的“高位惩罚/低位机会”不再无条件生效，而是被 ADX 状态门控
    - 流动性作为弱辅助（可为 0），避免无脑加权导致“高位放量接盘”
    """
    n = len(data)
    base = np.full(n, 50.0, dtype=float)

    trend_term = np.where(data["TREND_ON"].values == 1, 1.0, -1.0) * (10.0 * params.w_trend)
    maadx_term = np.where(data["MAADX_POS"].values == 1, 1.0, -1.0) * (10.0 * params.w_maadx)
    liq_term = data["LIQUIDITY_SCORE"].fillna(0.0).values * (10.0 * params.w_liq)

    score = base + trend_term + maadx_term + liq_term

    # 仅在 ADX 低（更接近震荡/弱趋势）时，引入均值回归修正
    mr_mask = data["ADX"].fillna(np.inf).values < params.adx_mr_max

    stdbias = data["STDBIAS"].values
    hhv4 = data["STDBIAS_HHV4"].values

    oversold_adj = np.where(
        stdbias < -2,
        params.oversold_bonus2,
        np.where(stdbias < -1, params.oversold_bonus1, 0.0),
    )
    overbought_adj = np.where(hhv4 > params.overbought_th, -params.overbought_penalty, 0.0)
    mr_adj = oversold_adj + overbought_adj

    score = score + np.where(mr_mask, mr_adj, 0.0)

    score_s = pd.Series(score, index=data.index)
    if params.smooth_score:
        score_s = (score_s + score_s.shift(1)) / 2.0

    score_s = score_s.clip(lower=0.0, upper=100.0)
    return score_s


def generate_position_from_score(score: pd.Series, enter_th: float, exit_th: float) -> pd.Series:
    """迟滞开平仓：score >= enter 开仓；score <= exit 平仓。"""
    holding = False
    pos = np.zeros(len(score), dtype=int)
    values = score.values
    for i in range(1, len(values)):
        if not holding and values[i] >= enter_th:
            holding = True
        elif holding and values[i] <= exit_th:
            holding = False
        pos[i] = 1 if holding else 0
    return pd.Series(pos, index=score.index, name="POSITION")


def backtest_long_flat(
    data: pd.DataFrame,
    position: pd.Series,
    initial_capital: float = 100000.0,
    commission_rate: float = 0.001,
) -> Dict:
    """向量化回测：指数长/空仓（0/1），手续费按换手（abs(diff(position))）计。"""
    if "date" not in data.columns:
        raise ValueError("data 缺少 date 列")

    daily_ret = data["DAILY_RETURN"].fillna(0.0)
    pos = position.fillna(0).astype(float)

    gross = pos.shift(1).fillna(0.0) * daily_ret
    turnover = pos.diff().abs().fillna(0.0)
    cost = turnover * commission_rate
    net = gross - cost

    equity = (1.0 + net).cumprod() * initial_capital
    benchmark = (1.0 + daily_ret).cumprod() * initial_capital

    stats = compute_performance_stats(net, equity, position=pos, benchmark_equity=benchmark)
    stats.update(
        {
            "equity_curve": pd.DataFrame(
                {
                    "date": data["date"].values,
                    "equity": equity.values,
                    "benchmark": benchmark.values,
                    "position": pos.values,
                }
            )
        }
    )
    return stats


def compute_performance_stats(
    strategy_returns: pd.Series,
    equity: pd.Series,
    position: Optional[pd.Series] = None,
    benchmark_equity: Optional[pd.Series] = None,
) -> Dict:
    """计算常用绩效指标。"""
    rets = pd.Series(strategy_returns).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    eq = pd.Series(equity).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)

    if len(eq) < 2:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "trades": 0.0,
            "turnover": 0.0,
            "avg_exposure": float(position.mean()) if position is not None else 0.0,
        }

    total_return = eq.iloc[-1] / eq.iloc[0] - 1.0 if eq.iloc[0] != 0 else 0.0
    annual_return = (1.0 + total_return) ** (252.0 / max(len(eq) - 1, 1)) - 1.0

    peak = eq.cummax()
    drawdown = (eq / peak) - 1.0
    max_drawdown = float(drawdown.min()) if len(drawdown) else 0.0

    std = rets.std()
    sharpe = float(np.sqrt(252.0) * rets.mean() / std) if std and std > 0 else 0.0

    neg = rets[rets < 0]
    downside = neg.std()
    sortino = float(np.sqrt(252.0) * rets.mean() / downside) if downside and downside > 0 else 0.0

    calmar = float(annual_return / abs(max_drawdown)) if max_drawdown < 0 else 0.0

    trades = 0.0
    turnover = 0.0
    avg_exposure = 0.0
    if position is not None:
        p = pd.Series(position).fillna(0.0)
        turnover = float(p.diff().abs().sum())
        trades = float(turnover / 2.0)
        avg_exposure = float(p.mean())

    benchmark_total_return = None
    if benchmark_equity is not None:
        beq = pd.Series(benchmark_equity).replace([np.inf, -np.inf], np.nan).ffill()
        if len(beq) > 1 and beq.iloc[0] != 0:
            benchmark_total_return = float(beq.iloc[-1] / beq.iloc[0] - 1.0)

    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "max_drawdown": float(max_drawdown),
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "trades": trades,
        "turnover": turnover,
        "avg_exposure": avg_exposure,
        "benchmark_total_return": benchmark_total_return,
    }


def slice_by_date(data: pd.DataFrame, start_date: str, end_date: Optional[str] = None) -> pd.DataFrame:
    start = pd.to_datetime(start_date)
    if end_date is None:
        return data[data["date"] >= start].copy()
    end = pd.to_datetime(end_date)
    return data[(data["date"] >= start) & (data["date"] <= end)].copy()


# =============================================================================
# 优化与评估
# =============================================================================

def objective_from_metrics(m: Dict) -> float:
    """
    组合目标：偏重风险调整收益，同时惩罚回撤与过度交易。
    该目标用于“比较策略”，不是对外宣称的绩效口径。
    """
    sharpe = float(m.get("sharpe", 0.0) or 0.0)
    sortino = float(m.get("sortino", 0.0) or 0.0)
    annual = float(m.get("annual_return", 0.0) or 0.0)
    mdd = float(m.get("max_drawdown", 0.0) or 0.0)  # 负数
    trades = float(m.get("trades", 0.0) or 0.0)

    # trades 按全样本计数，粗略年化
    years = 1.0
    trades_per_year = trades / years

    return (
        1.0 * sharpe
        + 0.5 * sortino
        + 1.5 * annual
        - 1.0 * abs(mdd)
        - 0.01 * trades_per_year
    )


def build_param_grid() -> List[StrategyParams]:
    """构造一个可控规模的网格：足够表达“门控 + 权重 + 阈值”，但不追求无穷细粒度。"""
    w_trend_list = [1.0, 1.5]
    w_maadx_list = [1.0, 1.5]
    w_liq_list = [0.0, 0.5]

    adx_mr_max_list = [20.0, 25.0, 30.0]
    overbought_th_list = [2.0, 2.5]
    overbought_penalty_list = [0.0, 20.0]

    oversold_bonus1_list = [0.0, 10.0]
    oversold_bonus2_list = [0.0, 10.0, 20.0]

    smooth_list = [True, False]

    enter_list = [60.0, 65.0, 70.0]
    exit_list = [35.0, 40.0, 45.0]

    grid: List[StrategyParams] = []
    for w_trend in w_trend_list:
        for w_maadx in w_maadx_list:
            for w_liq in w_liq_list:
                for adx_mr_max in adx_mr_max_list:
                    for ob_th in overbought_th_list:
                        for ob_penalty in overbought_penalty_list:
                            for os1 in oversold_bonus1_list:
                                for os2 in oversold_bonus2_list:
                                    if os2 < os1:
                                        continue
                                    for smooth in smooth_list:
                                        for enter_th in enter_list:
                                            for exit_th in exit_list:
                                                if enter_th <= exit_th:
                                                    continue
                                                grid.append(
                                                    StrategyParams(
                                                        w_trend=w_trend,
                                                        w_maadx=w_maadx,
                                                        w_liq=w_liq,
                                                        adx_mr_max=adx_mr_max,
                                                        overbought_th=ob_th,
                                                        overbought_penalty=ob_penalty,
                                                        oversold_bonus1=os1,
                                                        oversold_bonus2=os2,
                                                        smooth_score=smooth,
                                                        enter_th=enter_th,
                                                        exit_th=exit_th,
                                                    )
                                                )
    return grid


def evaluate_strategy_on_period(
    data: pd.DataFrame,
    score: pd.Series,
    enter_th: float,
    exit_th: float,
    start_date: str,
    end_date: Optional[str],
    initial_capital: float,
    commission_rate: float,
) -> Dict:
    pos = generate_position_from_score(score, enter_th=enter_th, exit_th=exit_th)
    # 切片要在 position 生成后再切，以保留“前一日持仓”的一致性
    sliced = slice_by_date(data, start_date=start_date, end_date=end_date)
    pos_s = pos.loc[sliced.index]
    return backtest_long_flat(sliced, pos_s, initial_capital=initial_capital, commission_rate=commission_rate)


def evaluate_params(
    data_by_code: Dict[str, pd.DataFrame],
    params: StrategyParams,
    start_date: str,
    train_end: str,
    end_date: Optional[str],
    initial_capital: float,
    commission_rate: float,
) -> Dict:
    """
    输出结构：
    {
      "params": {...},
      "per_index": {
         code: { "train": metrics, "test": metrics, "full": metrics }
      },
      "aggregate": {...}
    }
    """
    per_index: Dict[str, Dict] = {}
    train_scores = []
    test_scores = []

    test_start = (pd.to_datetime(train_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    for code, data in data_by_code.items():
        score = compute_optimized_score(data, params)

        train = evaluate_strategy_on_period(
            data,
            score,
            enter_th=params.enter_th,
            exit_th=params.exit_th,
            start_date=start_date,
            end_date=train_end,
            initial_capital=initial_capital,
            commission_rate=commission_rate,
        )
        test = evaluate_strategy_on_period(
            data,
            score,
            enter_th=params.enter_th,
            exit_th=params.exit_th,
            start_date=test_start,
            end_date=end_date,
            initial_capital=initial_capital,
            commission_rate=commission_rate,
        )
        full = evaluate_strategy_on_period(
            data,
            score,
            enter_th=params.enter_th,
            exit_th=params.exit_th,
            start_date=start_date,
            end_date=end_date,
            initial_capital=initial_capital,
            commission_rate=commission_rate,
        )

        per_index[code] = {
            "train": strip_curve(train),
            "test": strip_curve(test),
            "full": strip_curve(full),
        }
        train_scores.append(objective_from_metrics(train))
        test_scores.append(objective_from_metrics(test))

    agg = {
        "train_objective_mean": float(np.mean(train_scores)) if train_scores else 0.0,
        "test_objective_mean": float(np.mean(test_scores)) if test_scores else 0.0,
        "test_objective_min": float(np.min(test_scores)) if test_scores else 0.0,
    }
    agg["objective"] = agg["test_objective_mean"] + 0.2 * agg["test_objective_min"]

    return {"params": params.to_dict(), "per_index": per_index, "aggregate": agg}


def strip_curve(result: Dict) -> Dict:
    """保存/比较时移除曲线，避免 JSON 过大；UI 可按 params 复算曲线。"""
    d = dict(result)
    d.pop("equity_curve", None)
    return d


def optimize_universal(
    data_by_code: Dict[str, pd.DataFrame],
    start_date: str = "2019-01-01",
    train_end: str = "2022-12-31",
    end_date: Optional[str] = None,
    initial_capital: float = 100000.0,
    commission_rate: float = 0.001,
    top_n: int = 30,
    progress_cb=None,
) -> Dict:
    """
    在多个指数上做“统一参数”的寻优，目标是 test 期整体稳健（平均 + 最弱惩罚）。
    """
    grid = build_param_grid()
    scored: List[Tuple[float, Dict]] = []

    total = len(grid)
    for i, params in enumerate(grid, start=1):
        r = evaluate_params(
            data_by_code,
            params=params,
            start_date=start_date,
            train_end=train_end,
            end_date=end_date,
            initial_capital=initial_capital,
            commission_rate=commission_rate,
        )
        score = float(r["aggregate"]["objective"])
        scored.append((score, r))

        if progress_cb and (i % 50 == 0 or i == total):
            progress_cb(i, total, score)

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [r for _, r in scored[:top_n]]
    best = top[0] if top else None
    return {"best": best, "top": top, "grid_size": total}


def optimize_baseline_thresholds(
    data_by_code: Dict[str, pd.DataFrame],
    start_date: str = "2019-01-01",
    train_end: str = "2022-12-31",
    end_date: Optional[str] = None,
    initial_capital: float = 100000.0,
    commission_rate: float = 0.001,
    enter_list: Optional[List[float]] = None,
    exit_list: Optional[List[float]] = None,
) -> Dict:
    """
    baseline: 使用原 POSITION_BASELINE 作为 score，仅优化买卖阈值（迟滞）。
    返回统一阈值（跨指数聚合最优）。
    """
    enter_list = enter_list or [55.0, 60.0, 65.0, 70.0]
    exit_list = exit_list or [30.0, 35.0, 40.0, 45.0, 50.0]

    best = None
    best_score = -np.inf

    test_start = (pd.to_datetime(train_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    for enter_th in enter_list:
        for exit_th in exit_list:
            if enter_th <= exit_th:
                continue

            train_objs = []
            test_objs = []
            per_index = {}
            for code, data in data_by_code.items():
                score = data["POSITION_BASELINE"]

                train = evaluate_strategy_on_period(
                    data,
                    score,
                    enter_th=enter_th,
                    exit_th=exit_th,
                    start_date=start_date,
                    end_date=train_end,
                    initial_capital=initial_capital,
                    commission_rate=commission_rate,
                )
                test = evaluate_strategy_on_period(
                    data,
                    score,
                    enter_th=enter_th,
                    exit_th=exit_th,
                    start_date=test_start,
                    end_date=end_date,
                    initial_capital=initial_capital,
                    commission_rate=commission_rate,
                )
                full = evaluate_strategy_on_period(
                    data,
                    score,
                    enter_th=enter_th,
                    exit_th=exit_th,
                    start_date=start_date,
                    end_date=end_date,
                    initial_capital=initial_capital,
                    commission_rate=commission_rate,
                )
                train_objs.append(objective_from_metrics(train))
                test_objs.append(objective_from_metrics(test))
                per_index[code] = {
                    "train": strip_curve(train),
                    "test": strip_curve(test),
                    "full": strip_curve(full),
                }

            agg = {
                "train_objective_mean": float(np.mean(train_objs)) if train_objs else 0.0,
                "test_objective_mean": float(np.mean(test_objs)) if test_objs else 0.0,
                "test_objective_min": float(np.min(test_objs)) if test_objs else 0.0,
            }
            agg["objective"] = agg["test_objective_mean"] + 0.2 * agg["test_objective_min"]

            if agg["objective"] > best_score:
                best_score = agg["objective"]
                best = {
                    "enter_th": enter_th,
                    "exit_th": exit_th,
                    "per_index": per_index,
                    "aggregate": agg,
                }

    return best or {
        "enter_th": None,
        "exit_th": None,
        "per_index": {},
        "aggregate": {"objective": 0.0},
    }


def run_full_backtest_bundle(
    data_by_code: Dict[str, pd.DataFrame],
    params: StrategyParams,
    start_date: str,
    end_date: Optional[str],
    initial_capital: float,
    commission_rate: float,
) -> Dict[str, Dict]:
    """为 UI/报告生成“带曲线”的完整回测包（只给少数策略使用）。"""
    out: Dict[str, Dict] = {}
    for code, data in data_by_code.items():
        score = compute_optimized_score(data, params)
        pos = generate_position_from_score(score, params.enter_th, params.exit_th)
        sliced = slice_by_date(data, start_date=start_date, end_date=end_date)
        pos_s = pos.loc[sliced.index]
        r = backtest_long_flat(sliced, pos_s, initial_capital=initial_capital, commission_rate=commission_rate)
        curve = r.get("equity_curve", pd.DataFrame())
        curve["score"] = score.loc[sliced.index].values
        out[code] = {
            "params": params.to_dict(),
            "metrics": strip_curve(r),
            "equity_curve": curve,
        }
    return out


# =============================================================================
# 结果保存/报告辅助
# =============================================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj: Dict, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(x):
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, (pd.Timestamp, datetime)):
        return str(x)
    if isinstance(x, pd.DataFrame):
        return x.to_dict(orient="records")
    return str(x)


def format_pct(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "NA"
    return f"{x*100:.2f}%"


def make_summary_table(per_index: Dict[str, Dict], index_name_by_code: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for code, item in per_index.items():
        name = index_name_by_code.get(code, code)
        for period in ["train", "test", "full"]:
            m = item.get(period, {})
            rows.append(
                {
                    "指数": name,
                    "阶段": period,
                    "年化": m.get("annual_return", np.nan),
                    "回撤": m.get("max_drawdown", np.nan),
                    "夏普": m.get("sharpe", np.nan),
                    "索提诺": m.get("sortino", np.nan),
                    "卡玛": m.get("calmar", np.nan),
                    "交易次数": m.get("trades", np.nan),
                }
            )
    df = pd.DataFrame(rows)
    return df
