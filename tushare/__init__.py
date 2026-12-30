"""
自定义 TuShare 扩展包，在不破坏第三方 ``tushare`` SDK 的前提下提供额外工具。

该模块会在运行时加载真实的第三方 ``tushare``，并将可用属性代理到原始模块，同时提供
``tushare.market_data`` 等辅助子模块。
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Iterable, List


_THIRD_PARTY_CACHE_KEY = "_tushare_third_party_module"


def _remove_repo_paths(paths: Iterable[str]) -> List[str]:
    """过滤掉指向当前仓库的路径，用于避免自定义包覆盖官方 tushare。"""
    package_dir = Path(__file__).resolve().parent
    project_root = package_dir.parent
    excluded = {package_dir.resolve(), project_root.resolve()}
    kept: List[str] = []
    for item in paths:
        try:
            resolved = Path(item).resolve()
        except Exception:  # noqa: BLE001
            kept.append(item)
            continue
        if resolved in excluded:
            continue
        kept.append(item)
    return kept


def _load_third_party() -> ModuleType:
    """加载第三方 tushare 模块，并进行缓存。"""
    if _THIRD_PARTY_CACHE_KEY in sys.modules:
        return sys.modules[_THIRD_PARTY_CACHE_KEY]

    package_name = "tushare"
    current_module = sys.modules.get(package_name)
    module: ModuleType | None = None

    original_sys_path = list(sys.path)
    try:
        sys.modules.pop(package_name, None)
        sys.path = _remove_repo_paths(sys.path)
        module = importlib.import_module(package_name)
    finally:
        if current_module is not None:
            sys.modules[package_name] = current_module
        elif module is not None:
            sys.modules[package_name] = module
        sys.path = original_sys_path

    if module is None:
        raise ImportError("未能加载第三方 tushare 模块，请确认已安装。")

    if hasattr(module, "__path__"):
        current_path = list(globals().get("__path__", []))
        for entry in module.__path__:  # type: ignore[attr-defined]
            if entry not in current_path:
                current_path.append(entry)
        globals()["__path__"] = current_path

    sys.modules[_THIRD_PARTY_CACHE_KEY] = module
    return module


def get_third_party_tushare() -> ModuleType:
    """返回第三方 tushare 模块实例。"""
    return _load_third_party()


def __getattr__(name: str):
    module = _load_third_party()
    try:
        return getattr(module, name)
    except AttributeError as exc:  # noqa: BLE001
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'") from exc


def __dir__():
    module = _load_third_party()
    combined = set(module.__dir__())
    combined.update(globals().keys())
    return sorted(combined)


__all__ = ["get_third_party_tushare"]

