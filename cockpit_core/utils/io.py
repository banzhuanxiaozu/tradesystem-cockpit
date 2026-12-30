"""
统一 IO 工具：优先读取 Parquet，回退 CSV；写入 Parquet 保持精简模式。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


def _json_serializer(obj: Any) -> Any:
    """处理 pandas/numpy 特殊类型的 JSON 序列化"""
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def read_csv_with_bom(path: Path, **kwargs) -> pd.DataFrame:
    """带 BOM 和中文列名的 CSV 安全读取。"""
    raw = path.read_bytes()
    encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    return pd.read_csv(path, encoding=encoding, **kwargs)


def read_parquet(path: Path, columns: Optional[list[str]] = None) -> pd.DataFrame:
    """读取 Parquet，路径不存在时返回空 DataFrame。"""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path, columns=columns)


def write_parquet(df: pd.DataFrame, path: Path, compression: str = "zstd") -> None:
    """写入 Parquet，自动创建父目录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression=compression, index=False)


def write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_json_serializer), encoding="utf-8")


def read_json(path: Path) -> Any:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
