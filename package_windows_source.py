from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Windows-friendly source zip (code + required assets).")
    parser.add_argument(
        "--output",
        default="",
        help="Output zip path. Default: dist/TradeSystem_Windows_Source_<YYYYMMDD>.zip",
    )
    parser.add_argument(
        "--include-big-data",
        action="store_true",
        help="Include large generated data folders (may be tens of GB). Default: exclude.",
    )
    return parser.parse_args()


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _ignore_factory(repo_root: Path, include_big_data: bool):
    always_ignore = {"__pycache__", ".DS_Store"}

    index_excludes = {
        "csi_data",
        "processed_data",
        "processed_weekly",
        "processed_weekly_ohlc",
        "weekly",
        "monthly",
        "logs",
        "optimizer_results",
        "optimizer_reports",
        "market_style_results",
        "processed_weekly_backup_20251229_102527",
    }
    total_excludes = {"logs", "indicator_results"}

    def ignore(dir_path: str, names: list[str]) -> set[str]:
        rel = Path(dir_path).resolve().relative_to(repo_root.resolve())
        ignored = set()

        for name in names:
            if name in always_ignore:
                ignored.add(name)
                continue
            if name.endswith(".pyc") or name.endswith(".pyo"):
                ignored.add(name)
                continue

            # Drop big generated outputs by default.
            if not include_big_data:
                if rel.parts[:1] == ("总量策略",) and name in {"data"}:
                    ignored.add(name)
                    continue
                if rel.parts[:1] == ("总量策略",) and name in total_excludes:
                    ignored.add(name)
                    continue
                if rel.parts[:1] == ("指数策略",):
                    if (
                        name in index_excludes
                        or name.startswith("processed_weekly_backup_")
                        or name.startswith("weekly_backup_")
                    ):
                        ignored.add(name)
                        continue

            # Clean noisy artifacts.
            if rel.parts[:1] == ("交易仪表盘",) and name == "dashboard_debug.log":
                ignored.add(name)
                continue
            if name.endswith(".log"):
                ignored.add(name)
                continue

        return ignored

    return ignore


def _ensure_placeholders(pkg_root: Path) -> None:
    # Placeholders for first-run update (so users can see expected folders)
    (pkg_root / "总量策略" / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (pkg_root / "总量策略" / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (pkg_root / "总量策略" / "data" / "cache").mkdir(parents=True, exist_ok=True)
    (pkg_root / "总量策略" / "data" / "weekly").mkdir(parents=True, exist_ok=True)
    (pkg_root / "总量策略" / "data" / "monthly").mkdir(parents=True, exist_ok=True)

    (pkg_root / "指数策略" / "csi_data").mkdir(parents=True, exist_ok=True)
    (pkg_root / "指数策略" / "processed_data").mkdir(parents=True, exist_ok=True)
    (pkg_root / "指数策略" / "processed_weekly").mkdir(parents=True, exist_ok=True)
    (pkg_root / "指数策略" / "weekly").mkdir(parents=True, exist_ok=True)
    (pkg_root / "指数策略" / "monthly").mkdir(parents=True, exist_ok=True)


def _write_manifest(pkg_root: Path, *, include_big_data: bool) -> None:
    lines: list[str] = []
    lines.append(f"build_time={datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"include_big_data={int(include_big_data)}")
    lines.append("")
    lines.append("files:")

    files: list[Path] = [p for p in pkg_root.rglob("*") if p.is_file()]
    for path in sorted(files):
        rel = path.relative_to(pkg_root).as_posix()
        size = path.stat().st_size
        lines.append(f"- {rel}\t{size}")

    (pkg_root / "PACKAGE_MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()

    repo_root = Path(__file__).resolve().parent
    dist_dir = repo_root / "dist"
    dist_dir.mkdir(exist_ok=True)

    date_tag = datetime.now().strftime("%Y%m%d")
    if args.output:
        output_zip = Path(args.output).expanduser().resolve()
    else:
        suffix = "WithData" if args.include_big_data else "Source"
        output_zip = dist_dir / f"TradeSystem_Windows_{suffix}_{date_tag}.zip"

    build_dir = dist_dir / "_build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    pkg_suffix = "WithData" if args.include_big_data else "Source"
    pkg_name = f"TradeSystem_Windows_{pkg_suffix}_{date_tag}"
    pkg_root = build_dir / pkg_name
    pkg_root.mkdir(parents=True, exist_ok=True)

    include_files = [
        "tradesystem.py",
        "update.py",
        "requirements.txt",
        "requirements_windows.txt",
        "setup_windows.bat",
        "run_tradesystem.bat",
        "run_update.bat",
        "README_WINDOWS.md",
        "font_config.py",
        "ui_scaling.py",
        "log_config.py",
        ".tushare_token",
        "user_default_indicators_config.json",
        "user_default_indices.json",
        "stock_pools_config.json",
    ]
    include_dirs = [
        "总量策略",
        "指数策略",
        "交易仪表盘",
        "futures_main_continuous",
        "tushare",
    ]
    if args.include_big_data:
        # Generic data folders at repo root (optional, but useful for offline usage).
        include_dirs.extend(["data", "results"])

    ignore = _ignore_factory(repo_root, include_big_data=bool(args.include_big_data))

    for rel in include_files:
        src = repo_root / rel
        if not src.exists():
            continue
        _copy_file(src, pkg_root / rel)

    for rel in include_dirs:
        src_dir = repo_root / rel
        if not src_dir.exists():
            continue
        shutil.copytree(src_dir, pkg_root / rel, ignore=ignore, dirs_exist_ok=True)

    _ensure_placeholders(pkg_root)
    _write_manifest(pkg_root, include_big_data=bool(args.include_big_data))

    # Write zip
    if output_zip.exists():
        output_zip.unlink()
    shutil.make_archive(str(output_zip.with_suffix("")), "zip", root_dir=build_dir, base_dir=pkg_name)

    print(f"OK: {output_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
