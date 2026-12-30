from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd


def base_dir() -> Path:
    return Path(__file__).resolve().parent


def data_paths(base: Optional[Path] = None) -> Dict[str, Path]:
    root = base or base_dir()
    return {
        "base": root,
        "raw": root / "data",
        "processed_daily": root / "processed_daily",
        "weekly": root / "weekly",
        "monthly": root / "monthly",
        "logs": root / "logs",
    }


def ensure_dirs(paths: Dict[str, Path]) -> None:
    for path in paths.values():
        if isinstance(path, Path):
            path.mkdir(parents=True, exist_ok=True)


def standardize_daily(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    if "trade_date" in data.columns and "date" not in data.columns:
        data["date"] = pd.to_datetime(data["trade_date"], errors="coerce")
    elif "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")

    if "vol" in data.columns and "volume" not in data.columns:
        data["volume"] = data["vol"]

    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        else:
            data[col] = 0.0

    if "date" in data.columns:
        data = data.sort_values("date")
        data = data.drop_duplicates(subset=["date"], keep="last")

    return data
