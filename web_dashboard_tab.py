#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Web 看板标签页：展示指数观察 HTML 报告。

若环境安装了 PyQt6-WebEngine，则嵌入渲染。
否则使用系统默认浏览器打开。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QUrl
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

WEBENGINE_AVAILABLE = False
try:
    from PyQt6.QtWebEngineWidgets import QWebEngineView

    WEBENGINE_AVAILABLE = True
except Exception:
    pass


class WebDashboardTab(QWidget):
    """指数观察 Web 看板标签页。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.html_path = Path("~/Desktop/TradeSystem_macOS20260119/data_lake/export/dashboard.html").expanduser()
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        # 顶部工具栏
        toolbar = QHBoxLayout()
        self.status_label = QLabel("检测中...")
        toolbar.addWidget(self.status_label)
        toolbar.addStretch()

        btn_refresh = QPushButton("刷新数据")
        btn_refresh.clicked.connect(self.refresh)
        toolbar.addWidget(btn_refresh)

        btn_open = QPushButton("在浏览器打开")
        btn_open.clicked.connect(self.open_in_browser)
        toolbar.addWidget(btn_open)

        layout.addLayout(toolbar)

        if WEBENGINE_AVAILABLE:
            self.web_view = QWebEngineView()
            layout.addWidget(self.web_view)
        else:
            fallback = QWidget()
            fallback_layout = QVBoxLayout(fallback)
            fallback_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
            info = QLabel(
                "PyQt6-WebEngine 未安装，无法内嵌渲染 HTML。\n"
                "请点击右上角“在浏览器打开”查看。"
            )
            info.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fallback_layout.addWidget(info)
            layout.addWidget(fallback)
            self.web_view = None

    def refresh(self) -> None:
        """重新生成 HTML 并加载。"""
        self.status_label.setText("正在生成看板...")
        script = Path(__file__).resolve().parent / "cockpit_core" / "web" / "generate_dashboard.py"
        if not script.exists():
            script = Path("~/Desktop/TradeSystem_macOS20260119/cockpit_core/web/generate_dashboard.py").expanduser()

        try:
            python = sys.executable
            subprocess.run([python, str(script)], check=True, capture_output=True, text=True)
            self.status_label.setText(f"看板已更新: {self.html_path}")
            if self.web_view is not None and self.html_path.exists():
                self.web_view.setUrl(QUrl.fromLocalFile(str(self.html_path)))
        except Exception as e:
            self.status_label.setText(f"刷新失败: {e}")

    def open_in_browser(self) -> None:
        if not self.html_path.exists():
            QMessageBox.warning(self, "文件不存在", f"看板文件不存在: {self.html_path}\n请先点击刷新。")
            return
        if sys.platform == "darwin":
            subprocess.run(["open", str(self.html_path)])
        elif sys.platform == "win32":
            os.startfile(str(self.html_path))  # type: ignore[attr-defined]
        else:
            subprocess.run(["xdg-open", str(self.html_path)])

    def on_tab_shown(self) -> None:
        """tab 切换到前台时自动刷新。"""
        QTimer.singleShot(200, self.refresh)
