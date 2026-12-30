#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utility helpers for locating index strategy data assets."""
from __future__ import annotations

import os
import re
from typing import Iterable, Iterator, Optional

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(MODULE_DIR)

EXCLUDED_INDEX_CODES: set[str] = {"746059", "000201"}


def normalize_index_code(value: object) -> str:
    """Normalize index code representation from Excel/CSV sources."""
    text = "" if value is None else str(value)
    text = text.strip().upper()
    text = re.sub(r"\.0+$", "", text)
    if text.isdigit() and len(text) < 6:
        text = text.zfill(6)
    return text


def is_excluded_index_code(value: object) -> bool:
    code = normalize_index_code(value)
    return bool(code) and code in EXCLUDED_INDEX_CODES


def _unique_paths(paths: Iterable[str]) -> Iterator[str]:
    """Yield normalized unique paths while preserving order."""
    seen: set[str] = set()
    for raw_path in paths:
        if not raw_path:
            continue
        norm_path = os.path.normpath(os.path.abspath(raw_path))
        if norm_path in seen:
            continue
        seen.add(norm_path)
        yield norm_path


def resolve_data_dir(preferred: Optional[str] = None) -> str:
    """
    Resolve the best-matching data directory for CSI index data.

    Returns an existing directory whenever possible; otherwise falls back to
    `指数策略/csi_data` (creating it if necessary).
    """
    candidates = []

    if preferred:
        if os.path.isabs(preferred):
            candidates.append(preferred)
        else:
            # Try relative to current working directory, module dir, and project root.
            candidates.append(os.path.abspath(preferred))
            candidates.append(os.path.join(MODULE_DIR, preferred))
            candidates.append(os.path.join(PROJECT_ROOT, preferred))

    # Known historical locations.
    candidates.extend(
        (
            os.path.join(MODULE_DIR, "csi_data"),
            os.path.join(PROJECT_ROOT, "指数策略", "csi_data"),
            os.path.join(PROJECT_ROOT, "csi_data"),
        )
    )

    for path in _unique_paths(candidates):
        if os.path.isdir(path):
            return path

    # Fall back to the canonical directory inside 指数策略.
    fallback = os.path.join(MODULE_DIR, "csi_data")
    os.makedirs(fallback, exist_ok=True)
    return os.path.normpath(fallback)


def find_codebook_file(
    filename: str = "ETF代码.xlsx", data_dir: Optional[str] = None
) -> Optional[str]:
    """
    Locate a codebook Excel file (e.g., ETF代码.xlsx) across common directories.

    Args:
        filename: Target Excel file name.
        data_dir: Optional data directory to use as an anchor.

    Returns:
        The absolute path to the file if found, else None.
    """
    resolved_data_dir = resolve_data_dir(data_dir) if data_dir else None
    parent_dir = (
        os.path.dirname(resolved_data_dir) if resolved_data_dir else MODULE_DIR
    )

    candidates = [
        os.path.join(resolved_data_dir, filename) if resolved_data_dir else "",
        os.path.join(parent_dir, "代码清单", filename),
        os.path.join(MODULE_DIR, "代码清单", filename),
        os.path.join(PROJECT_ROOT, "指数策略", "代码清单", filename),
        os.path.join(PROJECT_ROOT, "代码清单", filename),
    ]

    for path in _unique_paths(candidates):
        if os.path.isfile(path):
            return path
    return None
