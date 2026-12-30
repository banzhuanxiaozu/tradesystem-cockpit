#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 `csi_data` 的日线数据重建周线数据，并在 `processed_weekly` 里生成带指标的 `_weekly.csv`。

用途：
- 修复部分指数历史缺失 open/high/low 导致的周线缺口（进而出现“持仓跨多年”的假象）。
- 让 weekly_data_manager 优先读取 `processed_weekly`，避免使用 legacy `weekly/` 里的问题数据。

注意：
- 若原始数据缺失开高低，这里会用 close 回填生成近似 OHLC（用于保证周线连续）。
- 若你想排除“仅收盘价回溯”的历史区间，可加 `--require-ohlc` 只使用 OHLC 都齐全的日线数据生成周线。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from tqdm import tqdm

from convert_to_weekly import IndexWeeklyConverter
from update_index_weekly_indicators import process_single_index


def _iter_daily_files(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        raise SystemExit(f"日线目录不存在: {data_dir}")

    files: list[Path] = []
    for p in sorted(data_dir.glob("*.csv")):
        if p.name == "index_names_mapping.csv":
            continue
        if p.name.startswith("all_"):
            continue
        files.append(p)
    return files


def _parse_code_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    if "-" in stem:
        return stem.split("-", 1)[0]
    if "_" in stem:
        return stem.split("_", 1)[0]
    return stem


def _read_daily_csv(path: Path) -> pd.DataFrame:
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb2312"]
    last_err: Optional[Exception] = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"读取失败: {path} ({last_err})")


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(Path(__file__).parent / "csi_data"))
    parser.add_argument("--out-dir", default=str(Path(__file__).parent / "processed_weekly"))
    parser.add_argument("--codes", nargs="*", default=None, help="只重建指定代码（空=全部）")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    parser.add_argument(
        "--require-ohlc",
        action="store_true",
        help="仅使用 open/high/low/close 都存在的日线数据生成周线（用于排除回溯仅收盘价区间）",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    data_dir = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = set(map(str, args.codes)) if args.codes else None
    daily_files = _iter_daily_files(data_dir)

    converter = IndexWeeklyConverter(data_dir=str(data_dir), weekly_dir=str(out_dir))

    failed: list[tuple[str, str]] = []
    summary_rows: list[dict] = []

    for daily_path in tqdm(daily_files, desc="Rebuild weekly", unit="file"):
        code = _parse_code_from_filename(daily_path.name)
        if wanted is not None and code not in wanted:
            continue

        out_path = out_dir / f"{code}_weekly.csv"
        if out_path.exists() and not args.overwrite:
            continue

        try:
            daily = _read_daily_csv(daily_path)

            # 统一列名
            rename_map = {}
            if "vol" in daily.columns and "volume" not in daily.columns:
                rename_map["vol"] = "volume"
            if rename_map:
                daily = daily.rename(columns=rename_map)

            # 统一数值类型
            for c in ["open", "high", "low", "close"]:
                if c in daily.columns:
                    daily[c] = pd.to_numeric(daily[c], errors="coerce")

            # 可选：只保留 OHLC 都齐全的日线（排除回溯仅收盘价区间）
            if args.require_ohlc:
                needed = [c for c in ["open", "high", "low", "close"] if c in daily.columns]
                if len(needed) == 4:
                    daily = daily.dropna(subset=needed)
                    daily = daily[(daily[needed] > 0).all(axis=1)]
                else:
                    failed.append((code, f"missing_cols_for_ohlc_filter:{needed}"))
                    continue

            # 记录可用区间
            try:
                dts = pd.to_datetime(daily.get("date"), errors="coerce")
                dts = dts.dropna()
                if not dts.empty:
                    summary_rows.append(
                        {
                            "code": code,
                            "file": daily_path.name,
                            "require_ohlc": bool(args.require_ohlc),
                            "daily_rows": int(len(daily)),
                            "daily_start": dts.min().strftime("%Y-%m-%d"),
                            "daily_end": dts.max().strftime("%Y-%m-%d"),
                        }
                    )
            except Exception:
                pass

            weekly = converter.convert_to_weekly(daily)
            if weekly is None or weekly.empty:
                failed.append((code, "empty_weekly"))
                continue

            weekly.to_csv(out_path, index=False, encoding="utf-8-sig")

            # 在输出文件上计算指标并覆盖写回
            _, ok, msg = process_single_index(str(out_path))
            if not ok:
                failed.append((code, msg))
                continue

        except Exception as e:
            failed.append((code, str(e)))
            continue

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(out_dir / "rebuild_weekly_summary.csv", index=False, encoding="utf-8-sig")

    if failed:
        report_path = out_dir / "rebuild_weekly_failures.csv"
        pd.DataFrame(failed, columns=["code", "error"]).to_csv(
            report_path, index=False, encoding="utf-8-sig"
        )
        print(f"[WARN] failures={len(failed)} saved: {report_path}")
    else:
        print("[OK] all rebuilt")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
