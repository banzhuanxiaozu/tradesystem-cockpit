"""Centralized helpers for configuring Chinese font fallback lists."""

from __future__ import annotations

from typing import Iterable, List, Sequence
import logging

CHINESE_FONT_FALLBACKS: List[str] = [
    "PingFang SC",
    "PingFang HK",
    "Hiragino Sans GB",
    "Songti SC",
    "Heiti SC",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
    "Arial Unicode MS",
]


def ensure_chinese_font(rc_target=None, extra_fonts: Sequence[str] | None = None) -> None:
    """Update matplotlib rcParams with a robust set of Chinese font fallbacks."""

    try:
        import matplotlib  # Lazy import so the helper can be used in non-GUI contexts
    except Exception as exc:  # pragma: no cover - best effort logging only
        logging.getLogger(__name__).debug("Matplotlib unavailable: %s", exc)
        return

    fonts: List[str] = list(CHINESE_FONT_FALLBACKS)
    if extra_fonts:
        # Preserve caller order while ensuring defaults remain as fallback
        ordered = list(extra_fonts) + [f for f in fonts if f not in extra_fonts]
        fonts = ordered

    rc = (rc_target or matplotlib).rcParams
    rc["font.family"] = "sans-serif"
    rc["font.sans-serif"] = fonts
    rc["axes.unicode_minus"] = False

