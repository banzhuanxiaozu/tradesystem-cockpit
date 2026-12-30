"""Utilities for applying consistent, screen-aware sizing to Qt widgets."""

from __future__ import annotations

from typing import Optional, Tuple

from PyQt6.QtCore import QRect
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QSizePolicy, QWidget

DEFAULT_MIN_WIDTH = 1280
DEFAULT_MIN_HEIGHT = 800


def _available_geometry() -> Optional[QRect]:
    app = QGuiApplication.instance()
    screen = app.primaryScreen() if app else None
    if screen is None:
        return None
    return screen.availableGeometry()


def compute_adaptive_size(
    *,
    width_ratio: float = 0.85,
    height_ratio: float = 0.85,
    min_width: int = DEFAULT_MIN_WIDTH,
    min_height: int = DEFAULT_MIN_HEIGHT,
    max_width: Optional[int] = None,
    max_height: Optional[int] = None,
    fallback_size: Tuple[int, int] = (1600, 900),
) -> Tuple[int, int]:
    """Compute a window size scaled to the primary screen."""
    geometry = _available_geometry()
    if geometry is None:
        width, height = fallback_size
    else:
        width = int(geometry.width() * width_ratio)
        height = int(geometry.height() * height_ratio)

    if min_width:
        width = max(width, min_width)
    if min_height:
        height = max(height, min_height)
    if max_width:
        width = min(width, max_width)
    if max_height:
        height = min(height, max_height)
    return width, height


def apply_screen_scaling(
    widget: QWidget,
    *,
    width_ratio: float = 0.85,
    height_ratio: float = 0.85,
    min_width: int = DEFAULT_MIN_WIDTH,
    min_height: int = DEFAULT_MIN_HEIGHT,
    max_width: Optional[int] = None,
    max_height: Optional[int] = None,
    fallback_size: Tuple[int, int] = (1600, 900),
) -> None:
    """Apply responsive sizing hints to the given widget."""
    width, height = compute_adaptive_size(
        width_ratio=width_ratio,
        height_ratio=height_ratio,
        min_width=min_width,
        min_height=min_height,
        max_width=max_width,
        max_height=max_height,
        fallback_size=fallback_size,
    )

    if min_width or min_height:
        widget.setMinimumSize(min_width or 0, min_height or 0)
    widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    # Only resize if the widget is top-level. When embedded in a tab the parent
    # layout will take care of sizing using the hints we just set.
    if widget.parent() is None:
        widget.resize(width, height)
