"""
HMM analysis for the trend liquidity ratio indicator.

This module integrates with the existing MarketIndicators pipeline to fetch the
`trend_liquidity_ratio` series, performs feature engineering, searches for the
best hidden state count, trains a Gaussian HMM model, and exports the decoded
market regimes together with auxiliary analytics (durations, transition matrix,
future probabilities).

The resulting CSV can be consumed by CLI tools or PyQt dashboards.
"""

from __future__ import annotations

import os
import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from hmmlearn import hmm

from utils.market_indicators import MarketIndicators

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Configuration

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_data_dir() -> str:
    """Determine data directory, honoring external DATA_PATH if provided."""
    env_path = os.environ.get("DATA_PATH")
    if env_path:
        return os.path.abspath(env_path)
    try:
        from config.config import Config

        return Config().DATA_PATH
    except Exception:
        return os.path.join(BASE_DIR, "data")


DATA_DIR = _resolve_data_dir()
os.makedirs(DATA_DIR, exist_ok=True)
DEFAULT_OUTPUT_CSV = os.path.join(DATA_DIR, "hmm_trend_liquidity_states.csv")
DEFAULT_OUTPUT_TRANSITIONS = os.path.join(
    DATA_DIR, "hmm_trend_liquidity_transition_matrix.csv"
)
DEFAULT_OUTPUT_DURATIONS = os.path.join(
    DATA_DIR, "hmm_trend_liquidity_state_durations.csv"
)
DEFAULT_OUTPUT_FUTURE = os.path.join(
    DATA_DIR, "hmm_trend_liquidity_future_probabilities.csv"
)

# Ordered interpretations aligned with increasing trend-liquidity mean.
STATE_LABELS = [
    "恐慌性探底",
    "熊市反弹",
    "低位快速杀跌",
    "筑底/复苏初期",
    "加速下跌",
    "中位快速回调",
    "牛市主升浪",
    "高位放量杀跌",
    "牛市中继/盘整",
    "高位盘整/筑顶",
    "极端高亢/顶部",
]


@dataclass
class HMMAnalysisResult:
    decoded: pd.DataFrame
    transition_matrix: pd.DataFrame
    durations: pd.DataFrame
    future_probabilities: pd.DataFrame
    n_states: int
    state_label_order: List[str]


# ---------------------------------------------------------------------------
# Data acquisition & feature engineering

def load_trend_liquidity_ratio(use_latest: bool = True) -> pd.Series:
    """Fetch trend-liquidity ratio via MarketIndicators."""
    indicators = MarketIndicators(DATA_DIR)
    series = indicators.load_trend_liquidity_ratio(use_latest=use_latest)
    if series is None or series.empty:
        raise FileNotFoundError(
            "无法加载趋势流动性比例数据，请先执行 market indicators 更新流程。"
        )

    series = series.copy()
    series.index = pd.to_datetime(series.index)
    series = series.sort_index()
    series = series.astype(float)
    series = series.replace([np.inf, -np.inf], np.nan).dropna()

    if series.empty:
        raise ValueError("趋势流动性比例数据为空或全部为缺失值。")

    return series


def build_feature_matrix(series: pd.Series) -> pd.DataFrame:
    """Create the feature matrix expected by the HMM."""
    df = pd.DataFrame({"value": series})
    df["daily_change"] = df["value"].pct_change().replace([np.inf, -np.inf], np.nan)
    df["daily_change"] = df["daily_change"].fillna(0.0)
    df["momentum_5d"] = df["value"].diff(5).fillna(0.0)
    return df


# ---------------------------------------------------------------------------
# HMM utilities

def find_optimal_state_count(
    X: np.ndarray,
    max_states: int = 11,
    random_state: int = 42,
    n_iter: int = 500,
) -> int:
    """Select the best number of hidden states by BIC."""
    if X.shape[0] < 30:
        return min(3, max_states)

    candidate_states = range(2, max_states + 1)
    bics: List[float] = []

    for n_components in candidate_states:
        model = hmm.GaussianHMM(
            n_components=n_components,
            covariance_type="full",
            n_iter=n_iter,
            random_state=random_state,
        )
        try:
            model.fit(X)
            bics.append(model.bic(X))
        except ValueError:
            bics.append(np.inf)

    finite_bics = [b for b in bics if math.isfinite(b)]
    if not finite_bics:
        return 3

    best_idx = int(np.argmin(bics))
    return candidate_states[best_idx]


def reorder_states_by_mean(
    model: hmm.GaussianHMM, hidden_states: np.ndarray
) -> Tuple[np.ndarray, Dict[int, int], List[int]]:
    """Reorder state indices by ascending mean of the primary feature."""
    means = model.means_[:, 0]
    order = np.argsort(means)
    mapping = {original_state: rank for rank, original_state in enumerate(order)}
    remapped = np.array([mapping[state] for state in hidden_states], dtype=int)
    return remapped, mapping, list(order)


def state_labels_for_count(n_states: int) -> List[str]:
    return [
        STATE_LABELS[i] if i < len(STATE_LABELS) else f"状态{i}"
        for i in range(n_states)
    ]


def compute_state_durations(
    states: np.ndarray, index: pd.Index, state_names: List[str]
) -> pd.DataFrame:
    durations: List[Dict[str, object]] = []
    current_state = states[0]
    run_length = 1
    start_date = index[0]

    for prev, curr, date in zip(states[:-1], states[1:], index[1:]):
        if curr == prev:
            run_length += 1
            continue

        durations.append(
            {
                "state": current_state,
                "state_name": state_names[current_state],
                "start_date": start_date,
                "end_date": date,
                "duration_days": run_length,
            }
        )
        current_state = curr
        run_length = 1
        start_date = date

    durations.append(
        {
            "state": current_state,
            "state_name": state_names[current_state],
            "start_date": start_date,
            "end_date": index[-1],
            "duration_days": run_length,
        }
    )

    durations_df = pd.DataFrame(durations)
    if not durations_df.empty:
        summary = durations_df.groupby(["state", "state_name"])["duration_days"].agg(
            ["count", "mean", "max"]
        )
        summary = summary.rename(
            columns={
                "count": "occurrences",
                "mean": "avg_duration_days",
                "max": "max_duration_days",
            }
        )
        summary = summary.reset_index()
    else:
        summary = pd.DataFrame(
            columns=[
                "state",
                "state_name",
                "occurrences",
                "avg_duration_days",
                "max_duration_days",
            ]
        )

    return summary


def future_state_probabilities(
    model: hmm.GaussianHMM,
    X: np.ndarray,
    mapping: Dict[int, int],
    order: List[int],
    state_labels: List[str],
    n_steps: int = 60,
) -> pd.DataFrame:
    posterior = model.predict_proba(X)[-1]
    reordered_posterior = np.zeros_like(posterior)
    for original_state, remapped_idx in mapping.items():
        reordered_posterior[remapped_idx] = posterior[original_state]

    probs = [reordered_posterior]
    trans_mat = model.transmat_
    reordered_trans = trans_mat[np.ix_(order, order)]

    current = reordered_posterior
    for _ in range(n_steps):
        current = current @ reordered_trans
        probs.append(current)

    df = pd.DataFrame(probs, columns=state_labels)
    df.index.name = "step"
    return df


def train_hmm_model(
    df: pd.DataFrame,
    n_states: int,
    n_iter: int = 1000,
    random_state: int = 42,
) -> Tuple[hmm.GaussianHMM, int]:
    X = df[["value", "daily_change", "momentum_5d"]].values
    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=n_iter,
        random_state=random_state,
    )
    model.fit(X)
    return model, n_states


# ---------------------------------------------------------------------------
# Public API

def run_hmm_analysis(
    *,
    use_latest: bool = True,
    n_states: int = len(STATE_LABELS),
    future_steps: int = 60,
    output_csv: str = DEFAULT_OUTPUT_CSV,
    output_transitions: str = DEFAULT_OUTPUT_TRANSITIONS,
    output_durations: str = DEFAULT_OUTPUT_DURATIONS,
    output_future: str = DEFAULT_OUTPUT_FUTURE,
) -> HMMAnalysisResult:
    """
    Execute the full HMM pipeline and persist outputs to CSV files.

    Returns
    -------
    HMMAnalysisResult
        In-memory copies of the decoded dataset and analytics.
    """
    series = load_trend_liquidity_ratio(use_latest=use_latest)
    feature_df = build_feature_matrix(series)

    n_states = int(max(2, min(n_states, len(STATE_LABELS))))
    model, n_states = train_hmm_model(
        feature_df,
        n_states=n_states,
    )

    feature_array = feature_df[["value", "daily_change", "momentum_5d"]].values
    hidden_states = model.predict(feature_array)
    remapped_states, mapping, order = reorder_states_by_mean(model, hidden_states)
    state_labels = state_labels_for_count(n_states)

    decoded = feature_df.copy()
    decoded["state"] = remapped_states
    decoded["state_name"] = [state_labels[idx] for idx in remapped_states]
    decoded.index.name = "date"

    # Transition matrix reordered by mean value
    transition_matrix = model.transmat_
    ordered_trans = transition_matrix[np.ix_(order, order)]
    transition_df = pd.DataFrame(
        ordered_trans,
        index=state_labels,
        columns=state_labels,
    )

    durations_df = compute_state_durations(remapped_states, decoded.index, state_labels)
    future_df = future_state_probabilities(
        model,
        feature_array,
        mapping,
        order,
        state_labels,
        n_steps=future_steps,
    )

    decoded.to_csv(output_csv, encoding="utf-8-sig")
    transition_df.to_csv(output_transitions, encoding="utf-8-sig")
    durations_df.to_csv(output_durations, encoding="utf-8-sig", index=False)
    future_df.to_csv(output_future, encoding="utf-8-sig")

    return HMMAnalysisResult(
        decoded=decoded,
        transition_matrix=transition_df,
        durations=durations_df,
        future_probabilities=future_df,
        n_states=n_states,
        state_label_order=state_labels,
    )


if __name__ == "__main__":
    try:
        result = run_hmm_analysis()
        print(
            f"HMM分析完成，状态数量：{result.n_states}，结果保存至：\n"
            f"  - {DEFAULT_OUTPUT_CSV}\n"
            f"  - {DEFAULT_OUTPUT_TRANSITIONS}\n"
            f"  - {DEFAULT_OUTPUT_DURATIONS}\n"
            f"  - {DEFAULT_OUTPUT_FUTURE}"
        )
    except Exception as exc:
        print(f"趋势流动性 HMM 分析失败：{exc}")
