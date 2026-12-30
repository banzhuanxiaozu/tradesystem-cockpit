#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
指数/期货状态查看器 - Index State Viewer
显示指数与期货的日线/周线/月线状态，包含趋势判断/ADX/STDBIAS/成交额等指标
表格布局，支持点击表头排序
"""

import os
import sys
import pandas as pd
from typing import Dict, List, Optional

# 导入 IndexViewer 用于双击打开K线图
from index_viewer import IndexViewer

try:
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QSplitter, QListWidget, QListWidgetItem, QLabel, QLineEdit,
        QPushButton, QFrame, QTableWidget, QTableWidgetItem, QHeaderView,
        QAbstractItemView, QMessageBox, QComboBox, QGroupBox
    )
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QFont, QColor, QBrush
    PYQT_VERSION = 6
except ImportError:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QSplitter, QListWidget, QListWidgetItem, QLabel, QLineEdit,
        QPushButton, QFrame, QTableWidget, QTableWidgetItem, QHeaderView,
        QAbstractItemView, QMessageBox, QComboBox, QGroupBox
    )
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFont, QColor, QBrush
    PYQT_VERSION = 5


# ============================================================================
# 颜色和样式常量
# ============================================================================

COLORS = {
    'bg_main': '#FFFBE6',
    'bg_card': '#FFFFFF',
    'border': '#E0E0E0',
    'accent': '#FF9800',
    'accent_hover': '#FF5722',
    'text_primary': '#333333',
    'text_secondary': '#666666',
    'gray': '#9E9E9E',
    'yellow': '#FFC107',
    'green': '#4CAF50',
    'red': '#F44336',
}

MAIN_STYLE = """
QMainWindow, QWidget {
    background-color: #FFFBE6;
    font-family: "Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", "SimHei", sans-serif;
}

QLabel {
    color: #333333;
}

QLineEdit {
    background-color: white;
    border: 1px solid #E0E0E0;
    border-radius: 4px;
    padding: 6px 10px;
    font-size: 12px;
}

QLineEdit:focus {
    border-color: #FF9800;
}

QListWidget {
    background-color: #FFFBE6;
    border: 1px solid #E0E0E0;
    border-radius: 4px;
    font-size: 11px;
}

QListWidget::item {
    padding: 4px 8px;
    border-bottom: 1px solid #F0F0F0;
}

QListWidget::item:selected {
    background-color: #FFF3E0;
    color: #FF5722;
}

QListWidget::item:hover {
    background-color: #FFF8E1;
}

QPushButton {
    background-color: #FF9800;
    color: white;
    border: none;
    border-radius: 4px;
    padding: 8px 16px;
    font-weight: bold;
    font-size: 12px;
}

QPushButton:hover {
    background-color: #FF5722;
}

QPushButton:pressed {
    background-color: #E64A19;
}

QPushButton#removeBtn {
    background-color: #757575;
}

QPushButton#removeBtn:hover {
    background-color: #616161;
}

QTableWidget {
    background-color: white;
    border: 1px solid #E0E0E0;
    border-radius: 4px;
    gridline-color: #E8E8E8;
    font-size: 12px;
}

QTableWidget::item {
    padding: 4px 8px;
}

QTableWidget::item:selected {
    background-color: #FFF3E0;
    color: #333333;
}

QHeaderView::section {
    background-color: #FFF8E1;
    color: #333333;
    padding: 8px 4px;
    border: none;
    border-right: 1px solid #E0E0E0;
    border-bottom: 2px solid #FF9800;
    font-weight: bold;
    font-size: 11px;
}

QHeaderView::section:hover {
    background-color: #FFE0B2;
}

QSplitter::handle {
    background-color: #E0E0E0;
}
"""


# ============================================================================
# 颜色工具函数
# ============================================================================

def get_trend_color(value) -> str:
    """BASICTREND颜色: 0=灰色(无趋势), 1=绿色(多头趋势)"""
    if pd.isna(value):
        return COLORS['gray']
    try:
        v = int(value)
        return {0: COLORS['gray'], 1: COLORS['green']}.get(v, COLORS['gray'])
    except:
        return COLORS['gray']


def get_adx_color(value) -> str:
    if pd.isna(value):
        return COLORS['gray']
    try:
        v = float(value)
        if v < 20:
            return COLORS['gray']
        elif v < 40:
            return COLORS['yellow']
        else:
            return COLORS['green']
    except:
        return COLORS['gray']


def get_stdbias_color(value) -> str:
    if pd.isna(value):
        return COLORS['gray']
    try:
        v = float(value)
        if v < -2:
            return COLORS['red']
        elif v > 2:
            return COLORS['green']
        else:
            return COLORS['gray']
    except:
        return COLORS['gray']


# ============================================================================
# 数据加载器
# ============================================================================

class BaseDataLoader:
    """数据加载器基类"""

    def __init__(self) -> None:
        self._cache: Dict[str, pd.DataFrame] = {}
        self._index_list: Optional[List[dict]] = None
        self._amount_multiplier = 1.0

    def get_available_indices(self) -> List[dict]:
        raise NotImplementedError

    def load_daily_data(self, code: str) -> Optional[pd.DataFrame]:
        raise NotImplementedError

    def load_weekly_data(self, code: str) -> Optional[pd.DataFrame]:
        raise NotImplementedError

    def load_monthly_data(self, code: str) -> Optional[pd.DataFrame]:
        raise NotImplementedError

    def get_latest_indicators(self, code: str, period: str = 'daily') -> dict:
        if period == 'daily':
            df = self.load_daily_data(code)
        elif period == 'weekly':
            df = self.load_weekly_data(code)
        elif period == 'monthly':
            df = self.load_monthly_data(code)
        else:
            return {}

        if df is None or df.empty:
            return {}

        if 'date' in df.columns:
            df = df.sort_values('date')

        # 如果没有 BASICTREND_SHORT 列，自动计算
        trend_col = 'BASICTREND_SHORT'
        if trend_col not in df.columns:
            df = self._calculate_basictrend_short(df)

        latest = df.iloc[-1]
        amount = self._normalize_amount(self._extract_amount(latest))
        return {
            'TREND': latest.get(trend_col, None),
            'ADX': latest.get('ADX', None),
            'STDBIAS': latest.get('STDBIAS', None),
            'AMOUNT': amount,
            'date': latest.get('date', '')
        }

    def _normalize_amount(self, amount: Optional[float]) -> Optional[float]:
        if amount is None or pd.isna(amount):
            return None
        try:
            return float(amount) * self._amount_multiplier
        except Exception:
            return None

    @staticmethod
    def _extract_amount(row: pd.Series) -> Optional[float]:
        for col in ('成交额', 'amount', 'turnover', '成交金额'):
            if col in row.index:
                value = row.get(col)
                if pd.notna(value):
                    return value
        return None

    def _calculate_basictrend_short(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算 BASICTREND_SHORT 指标（不含MA200约束）
        条件：1.DMP>DMN 2.ADX>DMN 3.收盘>MA30 4.MA60向上
        """
        result = df.copy()
        try:
            # 检查必要列
            required_cols = ['DMP', 'DMN', 'ADX', 'MA30', 'MA60']
            # 如果没有收盘列，尝试用close
            close_col = '收盘' if '收盘' in result.columns else 'close'

            if not all(col in result.columns for col in required_cols):
                result['BASICTREND_SHORT'] = 0
                return result
            if close_col not in result.columns:
                result['BASICTREND_SHORT'] = 0
                return result

            ma60_slope = result['MA60'].diff()
            cond1 = result['DMP'] > result['DMN']
            cond2 = result['ADX'] > result['DMN']
            cond3 = result[close_col] > result['MA30']
            cond4 = ma60_slope > 0

            all_conditions = (cond1 & cond2 & cond3 & cond4).fillna(False)
            result['BASICTREND_SHORT'] = all_conditions.astype(int)
        except Exception as e:
            print(f"计算BASICTREND_SHORT失败: {e}")
            result['BASICTREND_SHORT'] = 0
        return result

    def get_condition_start_date(self, code: str, period: str = 'daily') -> str:
        """
        获取条件（BASICTREND_SHORT=1 且 ADX>20）开始满足的起始日期
        返回条件从不满足变为满足的那天日期

        Args:
            code: 指数/期货代码
            period: 'daily' 或 'weekly'
        """
        if period == 'daily':
            df = self.load_daily_data(code)
        elif period == 'weekly':
            df = self.load_weekly_data(code)
        else:
            return ""

        if df is None or df.empty:
            return ""

        if 'date' in df.columns:
            df = df.sort_values('date')

        # 如果没有 BASICTREND_SHORT 列，自动计算
        trend_col = 'BASICTREND_SHORT'
        if trend_col not in df.columns:
            df = self._calculate_basictrend_short(df)

        if trend_col not in df.columns or 'ADX' not in df.columns:
            return ""

        # 计算条件是否满足
        df = df.copy()
        df['condition'] = (df[trend_col] == 1) & (df['ADX'] > 20)

        # 检查最新一行是否满足条件
        if not df['condition'].iloc[-1]:
            return ""  # 当前不满足条件，不显示

        condition_values = df['condition'].values
        dates = df['date'].values if 'date' in df.columns else None

        if dates is None:
            return ""

        start_idx = len(condition_values) - 1
        for i in range(len(condition_values) - 2, -1, -1):
            if not condition_values[i]:
                start_idx = i + 1
                break
            start_idx = i

        start_date = str(dates[start_idx])
        if len(start_date) >= 10:
            return start_date[2:10]
        return start_date

    def get_gain_since_start(self, code: str, period: str = 'daily') -> float:
        """
        计算从起始日期到现在的涨幅
        返回涨幅百分比，如果不满足条件则返回None
        """
        if period == 'daily':
            df = self.load_daily_data(code)
        elif period == 'weekly':
            df = self.load_weekly_data(code)
        else:
            return None

        if df is None or df.empty:
            return None

        if 'date' in df.columns:
            df = df.sort_values('date')

        trend_col = 'BASICTREND_SHORT'
        if trend_col not in df.columns:
            df = self._calculate_basictrend_short(df)

        if trend_col not in df.columns or 'ADX' not in df.columns:
            return None

        # 找收盘价列
        close_col = '收盘' if '收盘' in df.columns else 'close'
        if close_col not in df.columns:
            return None

        df = df.copy()
        df['condition'] = (df[trend_col] == 1) & (df['ADX'] > 20)

        # 当前不满足条件
        if not df['condition'].iloc[-1]:
            return None

        condition_values = df['condition'].values

        # 找到起始位置
        start_idx = len(condition_values) - 1
        for i in range(len(condition_values) - 2, -1, -1):
            if not condition_values[i]:
                start_idx = i + 1
                break
            start_idx = i

        # 计算涨幅
        start_price = df[close_col].iloc[start_idx]
        current_price = df[close_col].iloc[-1]

        if pd.isna(start_price) or pd.isna(current_price) or start_price == 0:
            return None

        gain = (current_price - start_price) / start_price * 100
        return gain

    def clear_cache(self):
        self._cache.clear()


class IndexDataLoader(BaseDataLoader):
    """指数数据加载器"""

    def __init__(self, base_path: str = None):
        super().__init__()
        if base_path is None:
            base_path = os.path.dirname(os.path.abspath(__file__))
        self.base_path = base_path

        self.daily_path = os.path.join(base_path, "processed_data")
        self.weekly_path = os.path.join(base_path, "weekly")
        self.monthly_path = os.path.join(base_path, "monthly")

    def get_available_indices(self) -> List[dict]:
        if self._index_list is not None:
            return self._index_list

        indices = []
        if os.path.exists(self.daily_path):
            for filename in os.listdir(self.daily_path):
                if filename.endswith("_indicators.csv"):
                    name_part = filename.replace("_indicators.csv", "")
                    if "-" in name_part:
                        parts = name_part.split("-", 1)
                        code = parts[0]
                        name = parts[1] if len(parts) > 1 else ""
                        indices.append({
                            'code': code,
                            'name': name,
                            'display': f"{code} - {name}"
                        })

        self._index_list = sorted(indices, key=lambda x: x['code'])
        return self._index_list

    def _find_daily_file(self, code: str) -> Optional[str]:
        if not os.path.exists(self.daily_path):
            return None
        for filename in os.listdir(self.daily_path):
            if filename.startswith(f"{code}-") and filename.endswith("_indicators.csv"):
                return os.path.join(self.daily_path, filename)
        return None

    def load_daily_data(self, code: str) -> Optional[pd.DataFrame]:
        cache_key = f"daily_{code}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        filepath = self._find_daily_file(code)
        if filepath and os.path.exists(filepath):
            try:
                df = pd.read_csv(filepath)
                self._cache[cache_key] = df
                return df
            except Exception as e:
                print(f"加载日线数据失败 {code}: {e}")
        return None

    def load_weekly_data(self, code: str) -> Optional[pd.DataFrame]:
        cache_key = f"weekly_{code}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        filepath = os.path.join(self.weekly_path, f"{code}_weekly.csv")
        if os.path.exists(filepath):
            try:
                df = pd.read_csv(filepath)
                self._cache[cache_key] = df
                return df
            except Exception as e:
                print(f"加载周线数据失败 {code}: {e}")
        return None

    def load_monthly_data(self, code: str) -> Optional[pd.DataFrame]:
        cache_key = f"monthly_{code}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        filepath = os.path.join(self.monthly_path, f"{code}_monthly.csv")
        if os.path.exists(filepath):
            try:
                df = pd.read_csv(filepath)
                self._cache[cache_key] = df
                return df
            except Exception as e:
                print(f"加载月线数据失败 {code}: {e}")
        return None


class FuturesDataLoader(BaseDataLoader):
    """期货数据加载器"""

    EXCHANGE_CODE_MAP = {
        "CFFEX": "CFX",
        "CZCE": "CZC",
        "SHFE": "SHF",
    }

    def __init__(self, base_path: str = None):
        super().__init__()
        if base_path is None:
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            base_path = os.path.join(project_root, "futures_main_continuous")
        self.base_path = base_path
        # 期货成交额通常以万元计，显示时统一换算为元
        self._amount_multiplier = 10000.0

        self.daily_path = os.path.join(base_path, "processed_daily")
        self.weekly_path = os.path.join(base_path, "weekly")
        self.monthly_path = os.path.join(base_path, "monthly")
        self.name_map = self._load_name_map()

    def _load_name_map(self) -> Dict[str, str]:
        name_map: Dict[str, str] = {}
        txt_path = os.path.join(self.base_path, "futures_product_list.txt")
        if not os.path.exists(txt_path):
            return name_map

        try:
            with open(txt_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = [part.strip() for part in line.split(",", 2)]
                    if len(parts) != 3:
                        continue
                    exchange, code, name = parts
                    exchange_code = self.EXCHANGE_CODE_MAP.get(exchange.upper(), exchange.upper())
                    full_code = f"{code}.{exchange_code}"
                    cleaned_name = self._clean_chinese_name(name)
                    name_map[full_code] = cleaned_name
        except Exception as e:
            print(f"加载期货名称映射失败: {e}")
        return name_map

    @staticmethod
    def _clean_chinese_name(name: str) -> str:
        if not name:
            return ""
        try:
            import re
            trimmed = re.sub(r"[0-9]+[A-Za-z]*$", "", name)
            chinese = "".join(re.findall(r"[\u4e00-\u9fff]+", trimmed))
            return chinese
        except Exception:
            return name

    def get_available_indices(self) -> List[dict]:
        if self._index_list is not None:
            return self._index_list

        indices = []
        if os.path.exists(self.daily_path):
            for filename in os.listdir(self.daily_path):
                if filename.endswith(".pkl"):
                    code = filename.replace(".pkl", "")
                    name = self.name_map.get(code, "")
                    display = f"{code} - {name}" if name else code
                    indices.append({
                        'code': code,
                        'name': name,
                        'display': display
                    })

        self._index_list = sorted(indices, key=lambda x: x['code'])
        return self._index_list

    def load_daily_data(self, code: str) -> Optional[pd.DataFrame]:
        cache_key = f"daily_{code}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        filepath = os.path.join(self.daily_path, f"{code}.pkl")
        if os.path.exists(filepath):
            try:
                df = pd.read_pickle(filepath)
                self._cache[cache_key] = df
                return df
            except Exception as e:
                print(f"加载日线数据失败 {code}: {e}")
        return None

    def load_weekly_data(self, code: str) -> Optional[pd.DataFrame]:
        cache_key = f"weekly_{code}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        filepath = os.path.join(self.weekly_path, f"{code}.pkl")
        if os.path.exists(filepath):
            try:
                df = pd.read_pickle(filepath)
                self._cache[cache_key] = df
                return df
            except Exception as e:
                print(f"加载周线数据失败 {code}: {e}")
        return None

    def load_monthly_data(self, code: str) -> Optional[pd.DataFrame]:
        cache_key = f"monthly_{code}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        filepath = os.path.join(self.monthly_path, f"{code}.pkl")
        if os.path.exists(filepath):
            try:
                df = pd.read_pickle(filepath)
                self._cache[cache_key] = df
                return df
            except Exception as e:
                print(f"加载月线数据失败 {code}: {e}")
        return None


# ============================================================================
# 自定义表格项（支持数值排序）
# ============================================================================

class NumericTableItem(QTableWidgetItem):
    """支持数值排序的表格项"""

    def __init__(self, display_text: str, sort_value: float = None):
        super().__init__(display_text)
        self._sort_value = sort_value if sort_value is not None else float('-inf')

    def __lt__(self, other):
        if isinstance(other, NumericTableItem):
            return bool(self._sort_value < other._sort_value)
        return super().__lt__(other)


# ============================================================================
# 指数选择器
# ============================================================================

class IndexSelector(QWidget):
    """左侧数据选择器"""

    def __init__(self, parent=None, label_prefix: str = "指数"):
        super().__init__(parent)
        self.label_prefix = label_prefix
        self.all_indices: List[dict] = []
        self.monitored_codes: set = set()
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(8)

        # 搜索框
        self.search_label = QLabel(f"搜索{self.label_prefix}:")
        self.search_label.setStyleSheet("font-weight: bold; font-size: 11px;")
        layout.addWidget(self.search_label)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("输入代码或名称...")
        self.search_edit.textChanged.connect(self._filter_indices)
        layout.addWidget(self.search_edit)

        # 可选指数列表
        self.available_label = QLabel(f"可选{self.label_prefix}:")
        self.available_label.setStyleSheet("font-weight: bold; font-size: 11px; margin-top: 8px;")
        layout.addWidget(self.available_label)

        self.available_list = QListWidget()
        self.available_list.setMinimumHeight(200)
        self.available_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        layout.addWidget(self.available_list)

        # 添加按钮
        add_btn = QPushButton("添加选中 ▼")
        add_btn.clicked.connect(self._on_add_clicked)
        layout.addWidget(add_btn)

        # 已监控指数列表
        self.monitored_label = QLabel(f"已监控{self.label_prefix}:")
        self.monitored_label.setStyleSheet("font-weight: bold; font-size: 11px; margin-top: 8px;")
        layout.addWidget(self.monitored_label)

        self.monitored_list = QListWidget()
        self.monitored_list.setMinimumHeight(120)
        self.monitored_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        layout.addWidget(self.monitored_list)

        # 移除按钮
        remove_btn = QPushButton("移除选中 ▲")
        remove_btn.setObjectName("removeBtn")
        remove_btn.clicked.connect(self._on_remove_clicked)
        layout.addWidget(remove_btn)

        layout.addStretch()

    def set_label(self, label_prefix: str):
        self.label_prefix = label_prefix
        self.search_label.setText(f"搜索{label_prefix}:")
        self.available_label.setText(f"可选{label_prefix}:")
        self.monitored_label.setText(f"已监控{label_prefix}:")

    def set_indices(self, indices: List[dict], monitored_codes: Optional[set] = None):
        self.all_indices = indices
        if monitored_codes is not None:
            self.monitored_codes = set(monitored_codes)
            self._refresh_monitored_list()
        self._refresh_available_list()

    def _refresh_available_list(self):
        self.available_list.clear()
        search_text = self.search_edit.text().lower()

        for index in self.all_indices:
            if index['code'] in self.monitored_codes:
                continue

            display = index['display']
            if search_text and search_text not in display.lower():
                continue

            item = QListWidgetItem(display)
            item.setData(Qt.ItemDataRole.UserRole, index)
            self.available_list.addItem(item)

    def _refresh_monitored_list(self):
        self.monitored_list.clear()
        for index in self.all_indices:
            if index['code'] in self.monitored_codes:
                item = QListWidgetItem(index['display'])
                item.setData(Qt.ItemDataRole.UserRole, index)
                self.monitored_list.addItem(item)

    def _filter_indices(self):
        self._refresh_available_list()

    def _on_add_clicked(self):
        """添加选中的指数（支持多选）"""
        selected_items = self.available_list.selectedItems()
        added = []

        for item in selected_items:
            index_data = item.data(Qt.ItemDataRole.UserRole)
            code = index_data['code']

            if code in self.monitored_codes:
                continue

            self.monitored_codes.add(code)

            # 添加到已监控列表
            new_item = QListWidgetItem(index_data['display'])
            new_item.setData(Qt.ItemDataRole.UserRole, index_data)
            self.monitored_list.addItem(new_item)

            added.append((code, index_data['name']))

        self._refresh_available_list()
        return added

    def _on_remove_clicked(self):
        """移除选中的指数（支持多选）"""
        selected_items = self.monitored_list.selectedItems()
        removed = []

        for item in selected_items:
            index_data = item.data(Qt.ItemDataRole.UserRole)
            code = index_data['code']
            self.monitored_codes.discard(code)
            row = self.monitored_list.row(item)
            self.monitored_list.takeItem(row)
            removed.append(code)

        self._refresh_available_list()
        return removed

    def get_add_callback(self):
        return self._on_add_clicked

    def get_remove_callback(self):
        return self._on_remove_clicked

    def remove_by_code(self, code: str):
        self.monitored_codes.discard(code)
        for i in range(self.monitored_list.count()):
            item = self.monitored_list.item(i)
            if item:
                data = item.data(Qt.ItemDataRole.UserRole)
                if data and data['code'] == code:
                    self.monitored_list.takeItem(i)
                    break
        self._refresh_available_list()


# ============================================================================
# 主窗口
# ============================================================================

class IndexStateViewer(QMainWindow):
    """指数/期货状态查看器主窗口"""

    # 表头定义 (BASICTREND_SHORT: 0=无趋势, 1=多头趋势)
    HEADERS = [
        ('代码', 77),
        ('名称', 140),
        ('日成交额', 96),
        ('日趋势', 50),
        ('日ADX', 55),
        ('日BIAS', 66),
        ('日起始', 112),
        ('日涨幅', 96),
        ('周趋势', 50),
        ('周ADX', 55),
        ('周BIAS', 66),
        ('周起始', 112),
        ('周涨幅', 96),
        ('月趋势', 50),
        ('月ADX', 55),
        ('月BIAS', 66),
        ('', 28),
    ]

    def __init__(self):
        super().__init__()

        self.setWindowTitle("指数/期货状态查看器")
        self.setMinimumSize(1100, 600)
        self.resize(1300, 750)

        self.dataset_labels = {
            "index": "指数",
            "futures": "期货",
        }
        self.data_loaders = {
            "index": IndexDataLoader(),
            "futures": FuturesDataLoader(),
        }
        self.current_dataset = "index"
        self.data_loader = self.data_loaders[self.current_dataset]
        self.monitored_by_dataset: Dict[str, set] = {
            "index": set(),
            "futures": set(),
        }
        self.index_data: Dict[str, dict] = {}  # {code: {name, daily, weekly, monthly}}
        self.index_map: Dict[str, dict] = {}

        # 存储打开的 IndexViewer 窗口引用，防止被垃圾回收
        self.viewer_windows: List = []

        self.setStyleSheet(MAIN_STYLE)
        self._create_ui()
        self._load_index_list()

    def _create_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # 左侧数据选择器
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        dataset_frame = QFrame()
        dataset_frame.setStyleSheet("""
            QFrame {
                background-color: #FFF8E1;
                border: 1px solid #E0E0E0;
                border-radius: 4px;
            }
            QLabel {
                font-size: 11px;
                color: #666666;
            }
            QComboBox {
                background-color: white;
                border: 1px solid #E0E0E0;
                border-radius: 3px;
                padding: 3px 6px;
                font-size: 11px;
                min-width: 80px;
            }
        """)
        dataset_layout = QHBoxLayout(dataset_frame)
        dataset_layout.setContentsMargins(8, 4, 8, 4)

        dataset_label = QLabel("数据类型")
        dataset_layout.addWidget(dataset_label)

        self.dataset_combo = QComboBox()
        self.dataset_combo.addItem(self.dataset_labels["index"], "index")
        self.dataset_combo.addItem(self.dataset_labels["futures"], "futures")
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)
        dataset_layout.addWidget(self.dataset_combo)

        left_layout.addWidget(dataset_frame)

        self.index_selector = IndexSelector(label_prefix=self.dataset_labels[self.current_dataset])
        self.index_selector.setMaximumWidth(260)
        self.index_selector.setMinimumWidth(200)
        left_layout.addWidget(self.index_selector)
        left_layout.addStretch()

        splitter.addWidget(left_container)

        # 右侧主区域
        main_area = self._create_main_area()
        splitter.addWidget(main_area)

        splitter.setSizes([240, 1000])
        main_layout.addWidget(splitter)

        # 连接信号
        add_btn = self.index_selector.findChild(QPushButton)
        for btn in self.index_selector.findChildren(QPushButton):
            if "添加" in btn.text():
                btn.clicked.disconnect()
                btn.clicked.connect(self._on_add_indices)
            elif "移除" in btn.text():
                btn.clicked.disconnect()
                btn.clicked.connect(self._on_remove_indices)

    def _create_main_area(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # 标题栏
        header_frame = QFrame()
        header_frame.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #FF5722, stop:1 #FF9800);
                border-radius: 6px;
                padding: 8px;
            }
        """)
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(15, 8, 15, 8)

        self.title_label = QLabel(f"{self.dataset_labels[self.current_dataset]}状态监控")
        self.title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: white;")
        header_layout.addWidget(self.title_label)

        header_layout.addStretch()

        # 刷新按钮
        refresh_btn = QPushButton("刷新数据")
        refresh_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(255,255,255,0.2);
                color: white;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: rgba(255,255,255,0.3);
            }
        """)
        refresh_btn.clicked.connect(self._refresh_all_data)
        header_layout.addWidget(refresh_btn)

        # 状态标签
        self.status_label = QLabel("已监控: 0")
        self.status_label.setStyleSheet("font-size: 12px; color: rgba(255,255,255,0.9);")
        header_layout.addWidget(self.status_label)

        layout.addWidget(header_frame)

        # 筛选栏
        filter_frame = self._create_filter_bar()
        layout.addWidget(filter_frame)

        # 表格
        self.table = QTableWidget()
        self.table.setColumnCount(len(self.HEADERS))
        self.table.setHorizontalHeaderLabels([h[0] for h in self.HEADERS])

        # 设置列宽 - 所有列固定宽度
        header = self.table.horizontalHeader()
        for i, (_, width) in enumerate(self.HEADERS):
            self.table.setColumnWidth(i, width)
            header.setSectionResizeMode(i, QHeaderView.ResizeMode.Fixed)

        # 设置行高
        self.table.verticalHeader().setDefaultSectionSize(28)

        # 启用排序
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        # 禁用编辑，防止双击时进入编辑模式
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setStyleSheet(self.table.styleSheet() + """
            QTableWidget {
                alternate-background-color: #FFFEF5;
            }
        """)

        # 垂直表头隐藏
        self.table.verticalHeader().setVisible(False)

        # 添加双击事件 - 双击代码或名称列打开K线图
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)

        layout.addWidget(self.table)

        return container

    def _create_filter_bar(self) -> QFrame:
        """创建筛选栏"""
        frame = QFrame()
        frame.setStyleSheet("""
            QFrame {
                background-color: #FFF8E1;
                border: 1px solid #E0E0E0;
                border-radius: 4px;
                padding: 4px;
            }
            QLabel {
                font-size: 11px;
                color: #666666;
            }
            QComboBox {
                background-color: white;
                border: 1px solid #E0E0E0;
                border-radius: 3px;
                padding: 3px 6px;
                font-size: 11px;
                min-width: 70px;
            }
            QComboBox:hover {
                border-color: #FF9800;
            }
            QComboBox::drop-down {
                border: none;
                width: 16px;
            }
        """)

        layout = QHBoxLayout(frame)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(8)

        # 筛选标签
        filter_label = QLabel("筛选:")
        filter_label.setStyleSheet("font-weight: bold; color: #FF5722;")
        layout.addWidget(filter_label)

        # 日趋势筛选 (默认=1)
        layout.addWidget(QLabel("日趋势"))
        self.filter_daily_trend = QComboBox()
        self.filter_daily_trend.addItems(["全部", "0", "1"])
        self.filter_daily_trend.setCurrentIndex(2)  # 默认 "1"
        self.filter_daily_trend.currentIndexChanged.connect(self._apply_filters)
        layout.addWidget(self.filter_daily_trend)

        # 日ADX筛选 (默认=20-40)
        layout.addWidget(QLabel("日ADX"))
        self.filter_daily_adx = QComboBox()
        self.filter_daily_adx.addItems(["全部", "20-40", ">20", ">40", "<20"])
        self.filter_daily_adx.setCurrentIndex(1)  # 默认 "20-40"
        self.filter_daily_adx.currentIndexChanged.connect(self._apply_filters)
        layout.addWidget(self.filter_daily_adx)

        # 周趋势筛选 (默认=1)
        layout.addWidget(QLabel("周趋势"))
        self.filter_weekly_trend = QComboBox()
        self.filter_weekly_trend.addItems(["全部", "0", "1"])
        self.filter_weekly_trend.setCurrentIndex(2)  # 默认 "1"
        self.filter_weekly_trend.currentIndexChanged.connect(self._apply_filters)
        layout.addWidget(self.filter_weekly_trend)

        # 周ADX筛选 (默认=20-40)
        layout.addWidget(QLabel("周ADX"))
        self.filter_weekly_adx = QComboBox()
        self.filter_weekly_adx.addItems(["全部", "20-40", ">20", ">40", "<20"])
        self.filter_weekly_adx.setCurrentIndex(1)  # 默认 "20-40"
        self.filter_weekly_adx.currentIndexChanged.connect(self._apply_filters)
        layout.addWidget(self.filter_weekly_adx)

        # 月趋势筛选
        layout.addWidget(QLabel("月趋势"))
        self.filter_monthly_trend = QComboBox()
        self.filter_monthly_trend.addItems(["全部", "0", "1"])
        self.filter_monthly_trend.currentIndexChanged.connect(self._apply_filters)
        layout.addWidget(self.filter_monthly_trend)

        # 月ADX筛选
        layout.addWidget(QLabel("月ADX"))
        self.filter_monthly_adx = QComboBox()
        self.filter_monthly_adx.addItems(["全部", "20-40", ">20", ">40", "<20"])
        self.filter_monthly_adx.currentIndexChanged.connect(self._apply_filters)
        layout.addWidget(self.filter_monthly_adx)

        layout.addStretch()

        # 重置筛选按钮
        reset_btn = QPushButton("重置")
        reset_btn.setFixedWidth(50)
        reset_btn.setStyleSheet("""
            QPushButton {
                background-color: #757575;
                padding: 4px 8px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #616161;
            }
        """)
        reset_btn.clicked.connect(self._reset_filters)
        layout.addWidget(reset_btn)

        # 显示筛选结果数
        self.filter_result_label = QLabel("")
        self.filter_result_label.setStyleSheet("color: #FF5722; font-weight: bold;")
        layout.addWidget(self.filter_result_label)

        return frame

    def _apply_filters(self):
        """应用筛选条件"""
        visible_count = 0
        total_count = self.table.rowCount()

        for row in range(total_count):
            show_row = True

            # 日趋势筛选
            daily_trend_filter = self.filter_daily_trend.currentText()
            if daily_trend_filter != "全部":
                item = self.table.item(row, 3)
                if item:
                    try:
                        val = int(item.text()) if item.text() != "--" else -1
                        if str(val) != daily_trend_filter:
                            show_row = False
                    except:
                        show_row = False

            # 日ADX筛选
            if show_row:
                daily_adx_filter = self.filter_daily_adx.currentText()
                if daily_adx_filter != "全部":
                    item = self.table.item(row, 4)
                    if item:
                        try:
                            val = float(item.text()) if item.text() != "--" else 0
                            if daily_adx_filter == "20-40" and (val < 20 or val > 40):
                                show_row = False
                            elif daily_adx_filter == ">20" and val <= 20:
                                show_row = False
                            elif daily_adx_filter == ">40" and val <= 40:
                                show_row = False
                            elif daily_adx_filter == "<20" and val >= 20:
                                show_row = False
                        except:
                            show_row = False

            # 周趋势筛选 (列8)
            if show_row:
                weekly_trend_filter = self.filter_weekly_trend.currentText()
                if weekly_trend_filter != "全部":
                    item = self.table.item(row, 8)
                    if item:
                        try:
                            val = int(item.text()) if item.text() != "--" else -1
                            if str(val) != weekly_trend_filter:
                                show_row = False
                        except:
                            show_row = False

            # 周ADX筛选 (列9)
            if show_row:
                weekly_adx_filter = self.filter_weekly_adx.currentText()
                if weekly_adx_filter != "全部":
                    item = self.table.item(row, 9)
                    if item:
                        try:
                            val = float(item.text()) if item.text() != "--" else 0
                            if weekly_adx_filter == "20-40" and (val < 20 or val > 40):
                                show_row = False
                            elif weekly_adx_filter == ">20" and val <= 20:
                                show_row = False
                            elif weekly_adx_filter == ">40" and val <= 40:
                                show_row = False
                            elif weekly_adx_filter == "<20" and val >= 20:
                                show_row = False
                        except:
                            show_row = False

            # 月趋势筛选 (列13)
            if show_row:
                monthly_trend_filter = self.filter_monthly_trend.currentText()
                if monthly_trend_filter != "全部":
                    item = self.table.item(row, 13)
                    if item:
                        try:
                            val = int(item.text()) if item.text() != "--" else -1
                            if str(val) != monthly_trend_filter:
                                show_row = False
                        except:
                            show_row = False

            # 月ADX筛选 (列14)
            if show_row:
                monthly_adx_filter = self.filter_monthly_adx.currentText()
                if monthly_adx_filter != "全部":
                    item = self.table.item(row, 14)
                    if item:
                        try:
                            val = float(item.text()) if item.text() != "--" else 0
                            if monthly_adx_filter == "20-40" and (val < 20 or val > 40):
                                show_row = False
                            elif monthly_adx_filter == ">20" and val <= 20:
                                show_row = False
                            elif monthly_adx_filter == ">40" and val <= 40:
                                show_row = False
                            elif monthly_adx_filter == "<20" and val >= 20:
                                show_row = False
                        except:
                            show_row = False

            # 设置行可见性
            self.table.setRowHidden(row, not show_row)
            if show_row:
                visible_count += 1

        # 更新筛选结果显示
        if visible_count < total_count:
            self.filter_result_label.setText(f"显示 {visible_count}/{total_count}")
        else:
            self.filter_result_label.setText("")

    def _reset_filters(self):
        """重置所有筛选条件"""
        self.filter_daily_trend.setCurrentIndex(0)
        self.filter_daily_adx.setCurrentIndex(0)
        self.filter_weekly_trend.setCurrentIndex(0)
        self.filter_weekly_adx.setCurrentIndex(0)
        self.filter_monthly_trend.setCurrentIndex(0)
        self.filter_monthly_adx.setCurrentIndex(0)
        # 显示所有行
        for row in range(self.table.rowCount()):
            self.table.setRowHidden(row, False)
        self.filter_result_label.setText("")

    def _on_dataset_changed(self):
        new_dataset = self.dataset_combo.currentData()
        if new_dataset == self.current_dataset:
            return

        # 保存当前选择
        self.monitored_by_dataset[self.current_dataset] = set(self.index_selector.monitored_codes)

        self.current_dataset = new_dataset
        self.data_loader = self.data_loaders[self.current_dataset]
        self.title_label.setText(f"{self.dataset_labels[self.current_dataset]}状态监控")

        self._load_index_list()

    def _load_index_list(self):
        try:
            indices = self.data_loader.get_available_indices()
            self.index_map = {item['code']: item for item in indices}

            monitored_codes = self.monitored_by_dataset[self.current_dataset]
            available_codes = {item['code'] for item in indices}
            monitored_codes = {code for code in monitored_codes if code in available_codes}
            if not monitored_codes:
                monitored_codes = {item['code'] for item in indices}
            self.monitored_by_dataset[self.current_dataset] = monitored_codes

            self.index_selector.set_label(self.dataset_labels[self.current_dataset])
            self.index_selector.set_indices(indices, monitored_codes=monitored_codes)
            self._reload_table()
        except Exception as e:
            QMessageBox.warning(self, "加载失败", f"加载数据列表失败: {e}")

    def _reload_table(self):
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self.index_data.clear()

        for code in sorted(self.index_selector.monitored_codes):
            info = self.index_map.get(code, {})
            name = info.get('name') or code
            self._add_index_row(code, name)

        self.table.setSortingEnabled(True)
        self._update_status()
        self._apply_filters()

    def _on_add_indices(self):
        """添加选中的指数"""
        added = self.index_selector._on_add_clicked()
        for code, name in added:
            self._add_index_row(code, name)
        self.monitored_by_dataset[self.current_dataset] = set(self.index_selector.monitored_codes)
        self._update_status()

    def _on_remove_indices(self):
        """移除选中的指数"""
        removed = self.index_selector._on_remove_clicked()
        for code in removed:
            self._remove_index_row(code)
        self.monitored_by_dataset[self.current_dataset] = set(self.index_selector.monitored_codes)
        self._update_status()

    def _add_index_row(self, code: str, name: str):
        """添加一行数据"""
        if code in self.index_data:
            return

        # 获取数据
        daily = self.data_loader.get_latest_indicators(code, 'daily')
        weekly = self.data_loader.get_latest_indicators(code, 'weekly')
        monthly = self.data_loader.get_latest_indicators(code, 'monthly')
        daily_start = self.data_loader.get_condition_start_date(code, 'daily')
        weekly_start = self.data_loader.get_condition_start_date(code, 'weekly')
        daily_gain = self.data_loader.get_gain_since_start(code, 'daily')
        weekly_gain = self.data_loader.get_gain_since_start(code, 'weekly')

        self.index_data[code] = {
            'name': name,
            'daily': daily,
            'weekly': weekly,
            'monthly': monthly,
            'daily_start': daily_start,
            'weekly_start': weekly_start,
            'daily_gain': daily_gain,
            'weekly_gain': weekly_gain
        }

        # 暂停排序
        self.table.setSortingEnabled(False)

        row = self.table.rowCount()
        self.table.insertRow(row)

        # 代码
        code_item = QTableWidgetItem(code)
        code_item.setData(Qt.ItemDataRole.UserRole, code)  # 存储code用于删除
        code_item.setForeground(QBrush(QColor('#FF5722')))
        font = code_item.font()
        font.setBold(True)
        code_item.setFont(font)
        self.table.setItem(row, 0, code_item)

        # 名称
        name_item = QTableWidgetItem(name)
        self.table.setItem(row, 1, name_item)

        # 日线指标
        self._set_amount_cell(row, 2, daily.get('AMOUNT'))
        self._set_indicator_cell(row, 3, daily.get('TREND'), 'TREND')
        self._set_indicator_cell(row, 4, daily.get('ADX'), 'ADX')
        self._set_indicator_cell(row, 5, daily.get('STDBIAS'), 'STDBIAS')
        self._set_date_cell(row, 6, daily_start)
        self._set_gain_cell(row, 7, daily_gain)

        # 周线指标
        self._set_indicator_cell(row, 8, weekly.get('TREND'), 'TREND')
        self._set_indicator_cell(row, 9, weekly.get('ADX'), 'ADX')
        self._set_indicator_cell(row, 10, weekly.get('STDBIAS'), 'STDBIAS')
        self._set_date_cell(row, 11, weekly_start)
        self._set_gain_cell(row, 12, weekly_gain)

        # 月线指标
        self._set_indicator_cell(row, 13, monthly.get('TREND'), 'TREND')
        self._set_indicator_cell(row, 14, monthly.get('ADX'), 'ADX')
        self._set_indicator_cell(row, 15, monthly.get('STDBIAS'), 'STDBIAS')

        # 删除按钮
        delete_btn = QPushButton("×")
        delete_btn.setFixedSize(26, 22)
        delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #E0E0E0;
                color: #666666;
                border-radius: 4px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #F44336;
                color: white;
            }
        """)
        delete_btn.clicked.connect(lambda checked, c=code: self._delete_row(c))
        self.table.setCellWidget(row, 16, delete_btn)

        # 恢复排序
        self.table.setSortingEnabled(True)

    def _set_indicator_cell(self, row: int, col: int, value, indicator_type: str):
        """设置指标单元格"""
        if value is None or pd.isna(value):
            display = "--"
            sort_value = float('-inf')
            color = COLORS['gray']
        else:
            try:
                if indicator_type == 'TREND':
                    v = int(value)
                    display = str(v)
                    sort_value = float(v)
                    color = get_trend_color(v)
                elif indicator_type == 'ADX':
                    v = float(value)
                    display = f"{v:.1f}"
                    sort_value = v
                    color = get_adx_color(v)
                elif indicator_type == 'STDBIAS':
                    v = float(value)
                    display = f"{v:.2f}"
                    sort_value = v
                    color = get_stdbias_color(v)
                else:
                    display = str(value)
                    sort_value = 0
                    color = COLORS['gray']
            except:
                display = "--"
                sort_value = float('-inf')
                color = COLORS['gray']

        item = NumericTableItem(display, sort_value)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setForeground(QBrush(QColor(color)))

        font = item.font()
        font.setBold(True)
        item.setFont(font)

        self.table.setItem(row, col, item)

    def _set_amount_cell(self, row: int, col: int, amount: float):
        """设置成交额单元格（显示为亿）"""
        if amount is None or pd.isna(amount):
            display = "--"
            color = COLORS['gray']
            sort_value = float('-inf')
        else:
            try:
                v = float(amount)
                display = f"{v / 1e8:.2f}亿"
                color = COLORS['text_primary']
                sort_value = v
            except Exception:
                display = "--"
                color = COLORS['gray']
                sort_value = float('-inf')

        item = NumericTableItem(display, sort_value)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setForeground(QBrush(QColor(color)))

        font = item.font()
        font.setBold(True)
        item.setFont(font)

        self.table.setItem(row, col, item)

    def _set_date_cell(self, row: int, col: int, date_str: str):
        """设置日期单元格"""
        if not date_str:
            display = "--"
            color = COLORS['gray']
        else:
            display = date_str
            color = COLORS['accent']  # 橙色显示日期

        item = QTableWidgetItem(display)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setForeground(QBrush(QColor(color)))

        font = item.font()
        font.setBold(True)
        item.setFont(font)

        self.table.setItem(row, col, item)

    def _set_gain_cell(self, row: int, col: int, gain: float):
        """设置涨幅单元格"""
        if gain is None or pd.isna(gain):
            display = "--"
            color = COLORS['gray']
            sort_value = float('-inf')
        else:
            display = f"{gain:+.1f}%"
            sort_value = gain
            if gain > 0:
                color = COLORS['green']
            elif gain < 0:
                color = COLORS['red']
            else:
                color = COLORS['gray']

        item = NumericTableItem(display, sort_value)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setForeground(QBrush(QColor(color)))

        font = item.font()
        font.setBold(True)
        item.setFont(font)

        self.table.setItem(row, col, item)

    def _delete_row(self, code: str):
        """删除指定行"""
        self.index_selector.remove_by_code(code)
        self._remove_index_row(code)
        self.monitored_by_dataset[self.current_dataset] = set(self.index_selector.monitored_codes)
        self._update_status()

    def _remove_index_row(self, code: str):
        """移除表格中的行"""
        if code not in self.index_data:
            return

        del self.index_data[code]

        # 查找并删除行
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item and item.data(Qt.ItemDataRole.UserRole) == code:
                self.table.removeRow(row)
                break

    def _refresh_all_data(self):
        """刷新所有数据"""
        self.data_loader.clear_cache()

        for row in range(self.table.rowCount()):
            code_item = self.table.item(row, 0)
            if not code_item:
                continue

            code = code_item.data(Qt.ItemDataRole.UserRole)
            if not code:
                continue

            daily = self.data_loader.get_latest_indicators(code, 'daily')
            weekly = self.data_loader.get_latest_indicators(code, 'weekly')
            monthly = self.data_loader.get_latest_indicators(code, 'monthly')
            daily_start = self.data_loader.get_condition_start_date(code, 'daily')
            weekly_start = self.data_loader.get_condition_start_date(code, 'weekly')
            daily_gain = self.data_loader.get_gain_since_start(code, 'daily')
            weekly_gain = self.data_loader.get_gain_since_start(code, 'weekly')

            self._set_amount_cell(row, 2, daily.get('AMOUNT'))
            self._set_indicator_cell(row, 3, daily.get('TREND'), 'TREND')
            self._set_indicator_cell(row, 4, daily.get('ADX'), 'ADX')
            self._set_indicator_cell(row, 5, daily.get('STDBIAS'), 'STDBIAS')
            self._set_date_cell(row, 6, daily_start)
            self._set_gain_cell(row, 7, daily_gain)

            self._set_indicator_cell(row, 8, weekly.get('TREND'), 'TREND')
            self._set_indicator_cell(row, 9, weekly.get('ADX'), 'ADX')
            self._set_indicator_cell(row, 10, weekly.get('STDBIAS'), 'STDBIAS')
            self._set_date_cell(row, 11, weekly_start)
            self._set_gain_cell(row, 12, weekly_gain)

            self._set_indicator_cell(row, 13, monthly.get('TREND'), 'TREND')
            self._set_indicator_cell(row, 14, monthly.get('ADX'), 'ADX')
            self._set_indicator_cell(row, 15, monthly.get('STDBIAS'), 'STDBIAS')

    def _update_status(self):
        count = len(self.index_data)
        label = self.dataset_labels.get(self.current_dataset, "")
        self.status_label.setText(f"已监控({label}): {count}")

    def _on_cell_double_clicked(self, row: int, col: int):
        """
        双击表格单元格事件处理
        当双击代码(col=0)或名称(col=1)列时，打开 IndexViewer 显示K线图
        """
        # 只处理代码列和名称列的双击
        if col not in (0, 1):
            return

        # 获取该行的代码
        code_item = self.table.item(row, 0)
        if not code_item:
            return

        code = code_item.data(Qt.ItemDataRole.UserRole)
        if not code:
            code = code_item.text()

        # 获取名称
        name_item = self.table.item(row, 1)
        name = name_item.text() if name_item else ""

        # 获取数据类型（指数或期货）
        data_type = self.current_dataset  # "index" 或 "futures"

        # 打开 IndexViewer 窗口
        self._open_index_viewer(code, name, data_type)

    def _open_index_viewer(self, code: str, name: str, data_type: str):
        """
        打开 IndexViewer 窗口显示K线图

        Args:
            code: 指数/期货代码
            name: 指数/期货名称
            data_type: 数据类型 "index" 或 "futures"
        """
        try:
            # 创建新的 IndexViewer 窗口
            viewer = IndexViewer(data_type=data_type)

            # 设置代码并触发查询
            viewer.index_code_entry.setText(code)

            # 更新窗口标题
            type_label = "期货" if data_type == "futures" else "指数"
            viewer.setWindowTitle(f"{type_label}K线图查看器 - {code} {name}")

            # 自动执行查询
            viewer.query_index()

            # 显示窗口
            viewer.show()

            # 保存窗口引用，防止被垃圾回收
            self.viewer_windows.append(viewer)

            # 连接窗口关闭信号，清理引用
            viewer.destroyed.connect(lambda: self._cleanup_viewer_window(viewer))

        except Exception as e:
            QMessageBox.warning(self, "打开失败", f"无法打开K线图查看器: {e}")

    def _cleanup_viewer_window(self, viewer):
        """清理已关闭的窗口引用"""
        try:
            if viewer in self.viewer_windows:
                self.viewer_windows.remove(viewer)
        except Exception:
            pass


# ============================================================================
# 主程序
# ============================================================================

def main():
    app = QApplication(sys.argv)

    font = QFont()
    font.setFamily("Microsoft YaHei")
    font.setPointSize(10)
    app.setFont(font)

    window = IndexStateViewer()
    window.show()

    sys.exit(app.exec() if PYQT_VERSION == 6 else app.exec_())


if __name__ == "__main__":
    main()
