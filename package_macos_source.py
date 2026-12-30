from __future__ import annotations

import argparse
import shutil
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a macOS Apple Silicon source zip (code + data + scripts).")
    parser.add_argument(
        "--output",
        default="",
        help="Output zip path. Default: dist/TradeSystem_macOS_AppleSilicon_WithData_OfflineDeps_<YYYYMMDD>.zip",
    )
    parser.add_argument(
        "--wheelhouse",
        default="",
        help="Optional wheelhouse directory to bundle as ./wheels (for offline install). "
        "If omitted, uses dist/_wheelhouse_macos_py311 and builds it if needed.",
    )
    parser.add_argument("--no-wheels", action="store_true", help="Do not bundle offline wheels directory.")
    parser.add_argument("--keep-build", action="store_true", help="Keep dist/_build_macos after zipping (debug).")
    return parser.parse_args()


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _ignore_factory(repo_root: Path):
    always_ignore = {"__pycache__", ".DS_Store", ".venv", ".vscode", ".claude", ".codex"}

    def ignore(_dir_path: str, names: list[str]) -> set[str]:
        ignored = set()
        for name in names:
            if name in always_ignore:
                ignored.add(name)
                continue
            if name.endswith((".pyc", ".pyo")):
                ignored.add(name)
                continue
            # Avoid bundling large Node deps & build artifacts (not needed for tradesystem/update).
            if name in {"node_modules", "dist", "build"}:
                ignored.add(name)
                continue
            # Drop noisy logs (data is kept).
            if name.endswith(".log"):
                ignored.add(name)
                continue
            if name == "dashboard_debug.log":
                ignored.add(name)
                continue
        return ignored

    return ignore


def _make_executable(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _ensure_wheelhouse(wheelhouse_dir: Path, requirements_file: Path) -> None:
    wheelhouse_dir.mkdir(parents=True, exist_ok=True)
    if any(wheelhouse_dir.glob("*.whl")):
        return

    print(f"[wheelhouse] downloading -> {wheelhouse_dir}")
    subprocess.run(
        [sys.executable, "-m", "pip", "download", "-r", str(requirements_file), "-d", str(wheelhouse_dir)],
        check=True,
    )

    # Some deps (e.g. jsonpath) may not publish wheels; build a wheel so setup can be fully offline.
    for sdist in sorted(wheelhouse_dir.glob("*.tar.gz")):
        if sdist.name.startswith("jsonpath-") and (not list(wheelhouse_dir.glob("jsonpath-*.whl"))):
            print(f"[wheelhouse] building wheel -> {sdist.name}")
            subprocess.run(
                [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(wheelhouse_dir), str(sdist)],
                check=True,
            )

    # Ensure pip/setuptools/wheel are available for offline bootstrap.
    subprocess.run(
        [sys.executable, "-m", "pip", "download", "--only-binary=:all:", "-d", str(wheelhouse_dir), "pip", "setuptools", "wheel"],
        check=True,
    )


def _write_manifest(pkg_root: Path) -> None:
    lines: list[str] = []
    lines.append(f"build_time={datetime.now().isoformat(timespec='seconds')}")
    lines.append("platform=macos_apple_silicon")
    lines.append("include_data=1")
    lines.append("")
    lines.append("files:")

    files = [p for p in pkg_root.rglob("*") if p.is_file()]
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
    bundle_wheels = not bool(args.no_wheels)
    pkg_slug = "TradeSystem_macOS_AppleSilicon_WithData_OfflineDeps" if bundle_wheels else "TradeSystem_macOS_AppleSilicon_WithData"

    if args.output:
        output_zip = Path(args.output).expanduser().resolve()
    else:
        output_zip = dist_dir / f"{pkg_slug}_{date_tag}.zip"

    build_dir = dist_dir / "_build_macos"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    pkg_name = f"{pkg_slug}_{date_tag}"
    pkg_root = build_dir / pkg_name
    pkg_root.mkdir(parents=True, exist_ok=True)

    include_files = [
        "tradesystem.py",
        "update.py",
        "requirements.txt",
        "requirements_macos.txt",
        "README_MACOS.md",
        "setup_macos.command",
        "run_tradesystem.command",
        "run_update.command",
        "font_config.py",
        "ui_scaling.py",
        "log_config.py",
        ".tushare_token",
        "user_default_indicators_config.json",
        "user_default_indices.json",
        "stock_pools_config.json",
    ]
    # Include all root-level python scripts to avoid missing-module issues in optional tabs.
    include_files.extend([p.name for p in repo_root.glob("*.py") if p.is_file()])
    include_dirs = [
        "总量策略",
        "指数策略",
        "交易仪表盘",
        "futures_main_continuous",
        "tushare",
        # Include existing data snapshots so the UI can be used immediately.
        "data",
        "results",
        "hkdata",
        "市场数据",
        "归档_20260105_稳健版",
        "归档_20260106_稳健版",
        "root_excel_archive_20251228",
    ]

    ignore = _ignore_factory(repo_root)

    for rel in sorted(dict.fromkeys(include_files)):
        src = repo_root / rel
        if not src.exists():
            continue
        _copy_file(src, pkg_root / rel)

    for rel in include_dirs:
        src_dir = repo_root / rel
        if not src_dir.exists():
            continue
        shutil.copytree(src_dir, pkg_root / rel, ignore=ignore, dirs_exist_ok=True)

    # Ensure command scripts are executable after unzip on macOS.
    for cmd in ("setup_macos.command", "run_tradesystem.command", "run_update.command"):
        path = pkg_root / cmd
        if path.exists():
            _make_executable(path)

    if bundle_wheels:
        if args.wheelhouse:
            wheelhouse_src = Path(args.wheelhouse).expanduser().resolve()
        else:
            wheelhouse_src = dist_dir / "_wheelhouse_macos_py311"
        _ensure_wheelhouse(wheelhouse_src, repo_root / "requirements_macos.txt")
        shutil.copytree(wheelhouse_src, pkg_root / "wheels", dirs_exist_ok=True)

    _write_manifest(pkg_root)

    if output_zip.exists():
        output_zip.unlink()
    shutil.make_archive(str(output_zip.with_suffix("")), "zip", root_dir=build_dir, base_dir=pkg_name)
    if not args.keep_build:
        shutil.rmtree(build_dir)
    print(f"OK: {output_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
