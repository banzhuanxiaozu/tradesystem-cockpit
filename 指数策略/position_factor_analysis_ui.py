#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
POSITION 因子贡献度分析 UI
专业的因子分析界面，支持多指数选择、可视化图表和报告导出
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QSpinBox, QDateEdit,
    QTableWidget, QTableWidgetItem, QHeaderView, QProgressBar, QTextEdit,
    QTabWidget, QFrame, QMessageBox, QFileDialog, QListWidget,
    QListWidgetItem, QGroupBox, QAbstractItemView
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QDate
from PyQt5.QtGui import QColor, QBrush

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'STHeiti', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 导入现有的指标计算函数
from custom_indicators import (
    calculate_liquidity_score, calculate_trend_state, calculate_maadx_state,
    stdbias, calculate_maadx
)


# ============================================================================
# 样式定义
# ============================================================================

STYLE_SHEET = """
QMainWindow {
    background-color: #f8fafc;
}

QGroupBox {
    font-weight: bold;
    font-size: 13px;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 12px;
    background-color: #ffffff;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 8px;
    color: #1e293b;
}

QPushButton {
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 500;
    font-size: 13px;
}

QPushButton#primaryBtn {
    background-color: #2563eb;
    color: white;
}

QPushButton#primaryBtn:hover {
    background-color: #1d4ed8;
}

QPushButton#primaryBtn:pressed {
    background-color: #1e40af;
}

QPushButton#successBtn {
    background-color: #10b981;
    color: white;
}

QPushButton#successBtn:hover {
    background-color: #059669;
}

QPushButton#dangerBtn {
    background-color: #ef4444;
    color: white;
}

QPushButton#dangerBtn:hover {
    background-color: #dc2626;
}

QPushButton#defaultBtn {
    background-color: #ffffff;
    color: #334155;
    border: 1px solid #cbd5e1;
}

QPushButton#defaultBtn:hover {
    background-color: #f1f5f9;
}

QTableWidget {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    background-color: #ffffff;
    gridline-color: #f1f5f9;
}

QTableWidget::item {
    padding: 8px;
}

QTableWidget::item:selected {
    background-color: #dbeafe;
    color: #1e40af;
}

QHeaderView::section {
    background-color: #f8fafc;
    padding: 10px;
    border: none;
    border-bottom: 2px solid #e2e8f0;
    font-weight: 600;
    color: #475569;
}

QListWidget {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    background-color: #ffffff;
    outline: none;
}

QListWidget::item {
    padding: 8px 12px;
    border-bottom: 1px solid #f1f5f9;
}

QListWidget::item:selected {
    background-color: #dbeafe;
    color: #1e40af;
}

QListWidget::item:hover {
    background-color: #f1f5f9;
}

QProgressBar {
    border: none;
    border-radius: 4px;
    background-color: #e2e8f0;
    height: 8px;
    text-align: center;
}

QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 4px;
}

QTabWidget::pane {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    background-color: #ffffff;
    padding: 12px;
}

QTabBar::tab {
    background-color: #f1f5f9;
    border: none;
    padding: 10px 20px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 500;
}

QTabBar::tab:selected {
    background-color: #ffffff;
    color: #2563eb;
    border-bottom: 2px solid #2563eb;
}

QTabBar::tab:hover:!selected {
    background-color: #e2e8f0;
}

QTextEdit {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    background-color: #ffffff;
    padding: 12px;
    font-family: 'Monaco', 'Consolas', 'Courier New', monospace;
    font-size: 12px;
}

QComboBox {
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px 12px;
    background-color: #ffffff;
    min-width: 120px;
}

QComboBox:hover {
    border-color: #2563eb;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QSpinBox, QDoubleSpinBox {
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px;
    background-color: #ffffff;
}

QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #2563eb;
}

QScrollArea {
    border: none;
    background-color: transparent;
}

QLabel#titleLabel {
    font-size: 24px;
    font-weight: bold;
    color: #1e293b;
}

QLabel#subtitleLabel {
    font-size: 14px;
    color: #64748b;
}

QLabel#sectionLabel {
    font-size: 15px;
    font-weight: 600;
    color: #334155;
}

QFrame#card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 16px;
}

QFrame#statCard {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 12px;
}
"""


# ============================================================================
# 分析工作线程
# ============================================================================

class AnalysisWorker(QThread):
    """因子分析工作线程"""
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, index_code, index_name, data_dir, buy_threshold, sell_threshold, start_date, end_date):
        super().__init__()
        self.index_code = index_code
        self.index_name = index_name
        self.data_dir = data_dir
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.start_date = start_date
        self.end_date = end_date

    def run(self):
        try:
            self.progress.emit(10, f"加载 {self.index_name} 数据...")
            df = self._load_data()

            self.progress.emit(30, "计算因子...")
            df = self._calculate_factors(df)

            self.progress.emit(50, "执行回测对比...")
            ablation_results = self._run_ablation_study(df)

            self.progress.emit(70, "分析相关性...")
            correlation_data = self._analyze_correlations(df)

            self.progress.emit(85, "分析交互效应...")
            interaction_data = self._analyze_interactions(df)

            self.progress.emit(95, "生成报告...")

            result = {
                'index_code': self.index_code,
                'index_name': self.index_name,
                'data': df,
                'ablation_results': ablation_results,
                'correlation_data': correlation_data,
                'interaction_data': interaction_data,
                'data_info': {
                    'records': len(df),
                    'start_date': df['date'].min().strftime('%Y-%m-%d'),
                    'end_date': df['date'].max().strftime('%Y-%m-%d')
                }
            }

            self.progress.emit(100, "完成!")
            self.finished.emit(result)

        except Exception as e:
            import traceback
            self.error.emit(f"分析失败: {str(e)}\n{traceback.format_exc()}")

    def _load_data(self):
        """加载指数数据"""
        for filename in os.listdir(self.data_dir):
            if filename.startswith(self.index_code) and filename.endswith('.csv'):
                filepath = os.path.join(self.data_dir, filename)
                df = pd.read_csv(filepath)
                df.columns = df.columns.str.lower()
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'])
                    df = df.sort_values('date').reset_index(drop=True)

                    # 根据日期范围过滤
                    if self.start_date:
                        df = df[df['date'] >= pd.to_datetime(self.start_date)]
                    if self.end_date:
                        df = df[df['date'] <= pd.to_datetime(self.end_date)]

                    df = df.reset_index(drop=True)
                return df
        raise FileNotFoundError(f"未找到指数 {self.index_code} 的数据文件")

    def _calculate_factors(self, df):
        """计算所有因子"""
        result = df.copy()

        # 计算基础指标
        if 'LIQUIDITY_SCORE' not in result.columns:
            result['LIQUIDITY_SCORE'] = calculate_liquidity_score(result)
        if 'STATE' not in result.columns:
            result['STATE'] = calculate_trend_state(result)
        if 'MAADXSTATE' not in result.columns:
            if 'MAADX' not in result.columns:
                result['MAADX'] = calculate_maadx(result)
            result['MAADXSTATE'] = calculate_maadx_state(result)
        if 'STDBIAS' not in result.columns:
            result['STDBIAS'] = stdbias(result)

        # 计算 A 系列因子
        result['A1'] = 50.0
        result['A2'] = result['LIQUIDITY_SCORE'] * 10
        result['A3'] = np.where((result['STATE'] == 1) | (result['STATE'] == -1), 1, -1) * 10
        result['A4'] = np.where(result['MAADXSTATE'] > 0, 1, -1) * 10

        result['STDBIAS_HHV4'] = result['STDBIAS'].rolling(window=4).max()
        result['A51'] = np.where(result['STDBIAS_HHV4'] > 2, -1, 0) * 20
        result['A52'] = np.where(result['STDBIAS'] < -1, 1, 0) * 10
        result['A53'] = np.where(result['STDBIAS'] < -2, 1, 0) * 10

        result['A_TOTAL'] = result['A1'] + result['A2'] + result['A3'] + result['A4'] + \
                            result['A51'] + result['A52'] + result['A53']

        # 计算 AA 系列
        result['AA'] = np.where(result['A_TOTAL'] > 65, result['A_TOTAL'] + 5, result['A_TOTAL'] - 5)
        result['AA1'] = np.minimum(result['AA'], 100)
        result['AA2'] = np.maximum(result['AA1'], 0)
        result['AA2_AVG'] = (result['AA2'] + result['AA2'].shift(1)) / 2
        result['AA3'] = np.where((result['AA2_AVG'] >= 50) | (result['AA2_AVG'] <= 20), result['AA2_AVG'], 0)
        result['AA4'] = np.where((result['AA2_AVG'] > 20) & (result['AA2_AVG'] < 50), 20, 0)
        result['POSITION'] = result['AA3'] + result['AA4']

        result['NEXT_RETURN'] = result['close'].pct_change().shift(-1)

        return result

    def _calculate_position_variant(self, df, exclude_factors=None, only_factors=None):
        """计算 POSITION 变体"""
        factors = ['A1', 'A2', 'A3', 'A4', 'A51', 'A52', 'A53']

        if only_factors:
            a_variant = pd.Series(50.0, index=df.index)
            for f in only_factors:
                if f in df.columns and f != 'A1':
                    a_variant += df[f]
        elif exclude_factors:
            a_variant = df['A1'].copy()
            for f in factors[1:]:
                if f not in exclude_factors:
                    a_variant += df[f]
        else:
            a_variant = df['A_TOTAL'].copy()

        aa = np.where(a_variant > 65, a_variant + 5, a_variant - 5)
        aa1 = np.minimum(aa, 100)
        aa2 = np.maximum(aa1, 0)
        aa2_avg = (aa2 + pd.Series(aa2).shift(1).values) / 2
        aa3 = np.where((aa2_avg >= 50) | (aa2_avg <= 20), aa2_avg, 0)
        aa4 = np.where((aa2_avg > 20) & (aa2_avg < 50), 20, 0)

        return pd.Series(aa3 + aa4, index=df.index)

    def _simple_backtest(self, df, position_col='POSITION'):
        """简化回测"""
        data = df.copy()

        data['signal'] = 0
        data.loc[data[position_col] > self.buy_threshold, 'signal'] = 1
        data.loc[data[position_col] < self.sell_threshold, 'signal'] = -1

        data['position'] = 0
        holding = False

        for i in range(1, len(data)):
            if not holding and data.iloc[i]['signal'] == 1:
                holding = True
            elif holding and data.iloc[i]['signal'] == -1:
                holding = False
            data.iloc[i, data.columns.get_loc('position')] = 1 if holding else 0

        data['daily_return'] = data['close'].pct_change()
        data['strategy_return'] = data['position'].shift(1) * data['daily_return']
        data['strategy_return'] = data['strategy_return'].fillna(0)

        commission_rate = 0.001
        data['position_change'] = data['position'].diff().abs()
        data['cost'] = data['position_change'] * commission_rate
        data['strategy_return_net'] = data['strategy_return'] - data['cost']

        data['equity'] = (1 + data['strategy_return_net']).cumprod() * 100000

        total_return = (data['equity'].iloc[-1] / 100000 - 1)
        days = len(data)
        annual_return = (1 + total_return) ** (252 / days) - 1 if days > 0 else 0

        peak = data['equity'].expanding().max()
        drawdown = (data['equity'] - peak) / peak
        max_drawdown = drawdown.min()

        daily_returns = data['strategy_return_net'].dropna()
        sharpe = np.sqrt(252) * daily_returns.mean() / daily_returns.std() if daily_returns.std() > 0 else 0

        # 计算索提诺比率 (Sortino Ratio) - 只考虑下行风险
        downside_returns = daily_returns[daily_returns < 0]
        downside_std = downside_returns.std() if len(downside_returns) > 0 else 0
        sortino = np.sqrt(252) * daily_returns.mean() / downside_std if downside_std > 0 else 0

        # 计算卡尔马比率 (Calmar Ratio) - 年化收益/最大回撤
        calmar = abs(annual_return / max_drawdown) if max_drawdown != 0 else 0

        trades = data['position_change'].sum() / 2

        # 计算胜率
        trade_returns = []
        entry_price = None
        for i in range(1, len(data)):
            if data.iloc[i]['position'] == 1 and data.iloc[i-1]['position'] == 0:
                entry_price = data.iloc[i]['close']
            elif data.iloc[i]['position'] == 0 and data.iloc[i-1]['position'] == 1:
                if entry_price is not None:
                    trade_returns.append(data.iloc[i]['close'] / entry_price - 1)

        win_rate = sum(1 for r in trade_returns if r > 0) / len(trade_returns) if trade_returns else 0

        # 计算盈亏比
        winning_trades = [r for r in trade_returns if r > 0]
        losing_trades = [r for r in trade_returns if r < 0]
        avg_win = np.mean(winning_trades) if winning_trades else 0
        avg_loss = abs(np.mean(losing_trades)) if losing_trades else 0
        profit_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0

        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'calmar_ratio': calmar,
            'trades': trades,
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'equity_curve': data[['date', 'equity']].copy()
        }

    def _run_ablation_study(self, df):
        """执行因子剔除回测"""
        variants = {
            '基准 (完整POSITION)': {'exclude': None, 'only': None},
            '无A2 (无流动性)': {'exclude': ['A2'], 'only': None},
            '无A3 (无趋势状态)': {'exclude': ['A3'], 'only': None},
            '无A4 (无ADX)': {'exclude': ['A4'], 'only': None},
            '无A51 (无高位惩罚)': {'exclude': ['A51'], 'only': None},
            '无A52A53 (无低位机会)': {'exclude': ['A52', 'A53'], 'only': None},
            '仅A3A4 (核心趋势)': {'exclude': None, 'only': ['A3', 'A4']},
            '仅A2 (仅流动性)': {'exclude': None, 'only': ['A2']},
            '仅STDBIAS系列': {'exclude': None, 'only': ['A51', 'A52', 'A53']},
        }

        results = {}
        for name, config in variants.items():
            df['POSITION_VARIANT'] = self._calculate_position_variant(
                df, exclude_factors=config['exclude'], only_factors=config['only']
            )
            result = self._simple_backtest(df, position_col='POSITION_VARIANT')
            results[name] = result

        return results

    def _analyze_correlations(self, df):
        """分析相关性"""
        factors = ['A2', 'A3', 'A4', 'A51', 'A52', 'A53', 'POSITION', 'NEXT_RETURN']
        valid_df = df[factors].dropna()

        if len(valid_df) < 10:
            return {'factor_return_corr': {}, 'factor_matrix': pd.DataFrame(), 'ic_analysis': {}}

        # 因子与收益相关性
        factor_return_corr = {}
        for f in factors[:-1]:
            corr = valid_df[f].corr(valid_df['NEXT_RETURN'])
            factor_return_corr[f] = corr if not np.isnan(corr) else 0

        # 因子间相关性
        factor_matrix = valid_df[['A2', 'A3', 'A4', 'A51', 'A52', 'A53']].corr()

        # IC 分析
        ic_analysis = {}
        for f in ['A2', 'A3', 'A4', 'A51', 'A52', 'A53', 'POSITION']:
            try:
                rolling_ic = df[f].rolling(20).corr(df['NEXT_RETURN'])
                ic_mean = rolling_ic.mean()
                ic_std = rolling_ic.std()
                ir = ic_mean / ic_std if ic_std > 0 and not np.isnan(ic_std) else 0
                ic_analysis[f] = {
                    'ic_mean': ic_mean if not np.isnan(ic_mean) else 0,
                    'ic_std': ic_std if not np.isnan(ic_std) else 0,
                    'ir': ir if not np.isnan(ir) else 0
                }
            except:
                ic_analysis[f] = {'ic_mean': 0, 'ic_std': 0, 'ir': 0}

        return {
            'factor_return_corr': factor_return_corr,
            'factor_matrix': factor_matrix,
            'ic_analysis': ic_analysis
        }

    def _analyze_interactions(self, df):
        """分析交互效应"""
        results = {}

        # A3 和 A4 交互
        try:
            both_positive = df[(df['A3'] == 10) & (df['A4'] == 10)]['NEXT_RETURN'].mean()
            a3_only = df[(df['A3'] == 10) & (df['A4'] == -10)]['NEXT_RETURN'].mean()
            a4_only = df[(df['A3'] == -10) & (df['A4'] == 10)]['NEXT_RETURN'].mean()
            both_negative = df[(df['A3'] == -10) & (df['A4'] == -10)]['NEXT_RETURN'].mean()

            results['a3_a4'] = {
                'both_positive': both_positive if not np.isnan(both_positive) else 0,
                'a3_only': a3_only if not np.isnan(a3_only) else 0,
                'a4_only': a4_only if not np.isnan(a4_only) else 0,
                'both_negative': both_negative if not np.isnan(both_negative) else 0,
                'synergy': (both_positive - (a3_only + a4_only) / 2) if not any(np.isnan([both_positive, a3_only, a4_only])) else 0
            }
        except:
            results['a3_a4'] = {'both_positive': 0, 'a3_only': 0, 'a4_only': 0, 'both_negative': 0, 'synergy': 0}

        # A51 效果
        try:
            a51_triggered = df[df['A51'] == -20]['NEXT_RETURN'].mean()
            a51_not_triggered = df[df['A51'] == 0]['NEXT_RETURN'].mean()
            results['a51'] = {
                'triggered': a51_triggered if not np.isnan(a51_triggered) else 0,
                'not_triggered': a51_not_triggered if not np.isnan(a51_not_triggered) else 0,
                'effectiveness': (a51_not_triggered - a51_triggered) if not any(np.isnan([a51_triggered, a51_not_triggered])) else 0
            }
        except:
            results['a51'] = {'triggered': 0, 'not_triggered': 0, 'effectiveness': 0}

        # 低位机会效果
        try:
            low_opp = df[(df['A52'] == 10) | (df['A53'] == 10)]['NEXT_RETURN'].mean()
            no_low_opp = df[(df['A52'] == 0) & (df['A53'] == 0)]['NEXT_RETURN'].mean()
            results['low_opportunity'] = {
                'triggered': low_opp if not np.isnan(low_opp) else 0,
                'not_triggered': no_low_opp if not np.isnan(no_low_opp) else 0,
                'effectiveness': (low_opp - no_low_opp) if not any(np.isnan([low_opp, no_low_opp])) else 0
            }
        except:
            results['low_opportunity'] = {'triggered': 0, 'not_triggered': 0, 'effectiveness': 0}

        return results


# ============================================================================
# 主界面
# ============================================================================

class PositionFactorAnalysisUI(QMainWindow):
    """POSITION 因子分析主界面"""

    def __init__(self, data_dir=None):
        super().__init__()
        self.data_dir = data_dir or os.path.join(os.path.dirname(__file__), 'csi_data')
        self.analysis_results = {}
        self.current_result = None
        self.worker = None

        self.initUI()
        self._load_available_indices()

    def initUI(self):
        """初始化UI"""
        self.setWindowTitle("POSITION 因子贡献度分析")
        self.setMinimumSize(1400, 900)
        self.setStyleSheet(STYLE_SHEET)

        # 主布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # 左侧面板 - 控制区
        left_panel = self._create_left_panel()
        left_panel.setFixedWidth(320)
        main_layout.addWidget(left_panel)

        # 右侧面板 - 结果区
        right_panel = self._create_right_panel()
        main_layout.addWidget(right_panel, 1)

    def _create_left_panel(self):
        """创建左侧控制面板"""
        panel = QFrame()
        panel.setObjectName("card")
        layout = QVBoxLayout(panel)
        layout.setSpacing(16)

        # 标题
        title = QLabel("因子分析控制台")
        title.setObjectName("titleLabel")
        layout.addWidget(title)

        subtitle = QLabel("分析 POSITION 策略的因子贡献度")
        subtitle.setObjectName("subtitleLabel")
        layout.addWidget(subtitle)

        layout.addSpacing(10)

        # 指数选择
        index_group = QGroupBox("选择指数")
        index_layout = QVBoxLayout(index_group)

        self.index_list = QListWidget()
        self.index_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.index_list.setMinimumHeight(200)
        index_layout.addWidget(self.index_list)

        # 搜索框
        search_layout = QHBoxLayout()
        self.search_input = QComboBox()
        self.search_input.setEditable(True)
        self.search_input.setPlaceholderText("搜索指数...")
        self.search_input.currentTextChanged.connect(self._filter_indices)
        search_layout.addWidget(self.search_input)
        index_layout.addLayout(search_layout)

        layout.addWidget(index_group)

        # 时间范围设置
        date_group = QGroupBox("时间范围")
        date_layout = QGridLayout(date_group)

        date_layout.addWidget(QLabel("开始日期:"), 0, 0)
        self.start_date = QDateEdit()
        self.start_date.setCalendarPopup(True)
        self.start_date.setDisplayFormat("yyyy-MM-dd")
        self.start_date.setDate(QDate(2019, 1, 1))  # 默认从2019年开始
        date_layout.addWidget(self.start_date, 0, 1)

        date_layout.addWidget(QLabel("结束日期:"), 1, 0)
        self.end_date = QDateEdit()
        self.end_date.setCalendarPopup(True)
        self.end_date.setDisplayFormat("yyyy-MM-dd")
        self.end_date.setDate(QDate.currentDate())  # 默认到今天
        date_layout.addWidget(self.end_date, 1, 1)

        layout.addWidget(date_group)

        # 参数设置
        param_group = QGroupBox("分析参数")
        param_layout = QGridLayout(param_group)

        param_layout.addWidget(QLabel("买入阈值:"), 0, 0)
        self.buy_threshold = QSpinBox()
        self.buy_threshold.setRange(0, 100)
        self.buy_threshold.setValue(20)
        param_layout.addWidget(self.buy_threshold, 0, 1)

        param_layout.addWidget(QLabel("卖出阈值:"), 1, 0)
        self.sell_threshold = QSpinBox()
        self.sell_threshold.setRange(0, 100)
        self.sell_threshold.setValue(50)
        param_layout.addWidget(self.sell_threshold, 1, 1)

        layout.addWidget(param_group)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("")
        self.status_label.setObjectName("subtitleLabel")
        layout.addWidget(self.status_label)

        # 按钮
        btn_layout = QVBoxLayout()

        self.analyze_btn = QPushButton("开始分析")
        self.analyze_btn.setObjectName("primaryBtn")
        self.analyze_btn.setFixedHeight(44)
        self.analyze_btn.clicked.connect(self._start_analysis)
        btn_layout.addWidget(self.analyze_btn)

        self.export_btn = QPushButton("导出报告")
        self.export_btn.setObjectName("successBtn")
        self.export_btn.setFixedHeight(44)
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export_report)
        btn_layout.addWidget(self.export_btn)

        layout.addLayout(btn_layout)

        layout.addStretch()

        return panel

    def _create_right_panel(self):
        """创建右侧结果面板"""
        panel = QFrame()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        # 选项卡
        self.tabs = QTabWidget()

        # Tab 1: 回测对比
        self.ablation_tab = self._create_ablation_tab()
        self.tabs.addTab(self.ablation_tab, "回测对比")

        # Tab 2: 相关性分析
        self.correlation_tab = self._create_correlation_tab()
        self.tabs.addTab(self.correlation_tab, "相关性分析")

        # Tab 3: 交互效应
        self.interaction_tab = self._create_interaction_tab()
        self.tabs.addTab(self.interaction_tab, "交互效应")

        # Tab 4: 图表可视化
        self.chart_tab = self._create_chart_tab()
        self.tabs.addTab(self.chart_tab, "图表可视化")

        # Tab 5: 完整报告
        self.report_tab = self._create_report_tab()
        self.tabs.addTab(self.report_tab, "完整报告")

        layout.addWidget(self.tabs)

        return panel

    def _create_ablation_tab(self):
        """创建回测对比选项卡"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # 统计卡片
        stats_layout = QHBoxLayout()
        self.stat_cards = {}
        for name in ['最优策略', '基准Sortino', '最优Sortino', 'Sortino提升']:
            card = QFrame()
            card.setObjectName("statCard")
            card_layout = QVBoxLayout(card)

            title_label = QLabel(name)
            title_label.setStyleSheet("color: #64748b; font-size: 12px;")
            card_layout.addWidget(title_label)

            value_label = QLabel("--")
            value_label.setStyleSheet("color: #1e293b; font-size: 24px; font-weight: bold;")
            card_layout.addWidget(value_label)

            self.stat_cards[name] = value_label
            stats_layout.addWidget(card)

        layout.addLayout(stats_layout)

        # 结果表格
        self.ablation_table = QTableWidget()
        self.ablation_table.setColumnCount(9)
        self.ablation_table.setHorizontalHeaderLabels([
            '策略变体', '总收益率', '年化收益', '最大回撤', '夏普比率', '索提诺', '卡尔马', '交易次数', '胜率'
        ])
        self.ablation_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.ablation_table.setAlternatingRowColors(True)
        layout.addWidget(self.ablation_table)

        return widget

    def _create_correlation_tab(self):
        """创建相关性分析选项卡"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # 因子-收益相关性表
        layout.addWidget(QLabel("因子与次日收益相关性"))
        self.corr_table = QTableWidget()
        self.corr_table.setColumnCount(3)
        self.corr_table.setHorizontalHeaderLabels(['因子', '相关系数', '评价'])
        self.corr_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.corr_table)

        # IC分析表
        layout.addWidget(QLabel("因子 IC 分析"))
        self.ic_table = QTableWidget()
        self.ic_table.setColumnCount(4)
        self.ic_table.setHorizontalHeaderLabels(['因子', 'IC均值', 'IC标准差', 'IR'])
        self.ic_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.ic_table)

        return widget

    def _create_interaction_tab(self):
        """创建交互效应选项卡"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        self.interaction_text = QTextEdit()
        self.interaction_text.setReadOnly(True)
        layout.addWidget(self.interaction_text)

        return widget

    def _create_chart_tab(self):
        """创建图表选项卡"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # 图表画布
        self.figure = Figure(figsize=(12, 8), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        # 图表类型选择
        chart_btn_layout = QHBoxLayout()

        self.chart_equity_btn = QPushButton("净值曲线对比")
        self.chart_equity_btn.setObjectName("defaultBtn")
        self.chart_equity_btn.clicked.connect(lambda: self._draw_chart('equity'))
        chart_btn_layout.addWidget(self.chart_equity_btn)

        self.chart_contrib_btn = QPushButton("因子贡献度")
        self.chart_contrib_btn.setObjectName("defaultBtn")
        self.chart_contrib_btn.clicked.connect(lambda: self._draw_chart('contribution'))
        chart_btn_layout.addWidget(self.chart_contrib_btn)

        self.chart_corr_btn = QPushButton("相关性热图")
        self.chart_corr_btn.setObjectName("defaultBtn")
        self.chart_corr_btn.clicked.connect(lambda: self._draw_chart('correlation'))
        chart_btn_layout.addWidget(self.chart_corr_btn)

        chart_btn_layout.addStretch()
        layout.addLayout(chart_btn_layout)

        return widget

    def _create_report_tab(self):
        """创建报告选项卡"""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        self.report_text = QTextEdit()
        self.report_text.setReadOnly(True)
        layout.addWidget(self.report_text)

        return widget

    def _load_available_indices(self):
        """加载可用指数列表"""
        self.available_indices = []

        if not os.path.exists(self.data_dir):
            QMessageBox.warning(self, "警告", f"数据目录不存在: {self.data_dir}")
            return

        for filename in os.listdir(self.data_dir):
            if filename.endswith('.csv'):
                parts = filename.replace('.csv', '').split('-', 1)
                if len(parts) >= 1:
                    code = parts[0]
                    name = parts[1] if len(parts) > 1 else code
                    self.available_indices.append((code, name))

        self.available_indices.sort(key=lambda x: x[0])
        self._populate_index_list()

    def _populate_index_list(self, filter_text=""):
        """填充指数列表"""
        self.index_list.clear()

        for code, name in self.available_indices:
            display_text = f"{code} - {name}"
            if filter_text.lower() in display_text.lower():
                item = QListWidgetItem(display_text)
                item.setData(Qt.ItemDataRole.UserRole, (code, name))
                self.index_list.addItem(item)

    def _filter_indices(self, text):
        """过滤指数列表"""
        self._populate_index_list(text)

    def _start_analysis(self):
        """开始分析"""
        selected_items = self.index_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "提示", "请先选择一个指数")
            return

        item = selected_items[0]
        code, name = item.data(Qt.ItemDataRole.UserRole)

        # 获取日期范围
        start_date_str = self.start_date.date().toString("yyyy-MM-dd")
        end_date_str = self.end_date.date().toString("yyyy-MM-dd")

        # 禁用按钮
        self.analyze_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        # 创建工作线程
        self.worker = AnalysisWorker(
            code, name, self.data_dir,
            self.buy_threshold.value(),
            self.sell_threshold.value(),
            start_date_str,
            end_date_str
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, value, message):
        """更新进度"""
        self.progress_bar.setValue(value)
        self.status_label.setText(message)

    def _on_finished(self, result):
        """分析完成"""
        self.current_result = result
        self.analysis_results[result['index_code']] = result

        self._update_ablation_tab(result)
        self._update_correlation_tab(result)
        self._update_interaction_tab(result)
        self._update_report_tab(result)
        self._draw_chart('equity')

        self.analyze_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText(f"分析完成: {result['index_name']}")

    def _on_error(self, error_msg):
        """处理错误"""
        self.analyze_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText("分析失败")
        QMessageBox.critical(self, "错误", error_msg)

    def _update_ablation_tab(self, result):
        """更新回测对比选项卡"""
        ablation = result['ablation_results']

        # 更新表格
        self.ablation_table.setRowCount(len(ablation))

        baseline_return = ablation.get('基准 (完整POSITION)', {}).get('total_return', 0)
        baseline_sortino = ablation.get('基准 (完整POSITION)', {}).get('sortino_ratio', 0)
        best_sortino_name = None
        best_sortino = baseline_sortino

        for row, (name, data) in enumerate(ablation.items()):
            self.ablation_table.setItem(row, 0, QTableWidgetItem(name))

            total_return = data.get('total_return', 0)
            annual_return = data.get('annual_return', 0)
            max_dd = data.get('max_drawdown', 0)
            sharpe = data.get('sharpe_ratio', 0)
            sortino = data.get('sortino_ratio', 0)
            calmar = data.get('calmar_ratio', 0)
            trades = data.get('trades', 0)
            win_rate = data.get('win_rate', 0)

            # 设置单元格
            items = [
                f"{total_return*100:.2f}%",
                f"{annual_return*100:.2f}%",
                f"{max_dd*100:.2f}%",
                f"{sharpe:.2f}",
                f"{sortino:.2f}",
                f"{calmar:.2f}",
                f"{trades:.0f}",
                f"{win_rate*100:.1f}%"
            ]

            for col, text in enumerate(items):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                # 着色 - 索提诺比率列特别高亮
                if col == 4:  # 索提诺比率列
                    if sortino > baseline_sortino:
                        item.setBackground(QBrush(QColor("#dcfce7")))  # 绿色
                    elif sortino < baseline_sortino:
                        item.setBackground(QBrush(QColor("#fee2e2")))  # 红色

                self.ablation_table.setItem(row, col + 1, item)

            # 找到索提诺比率最高的策略
            if sortino > best_sortino:
                best_sortino = sortino
                best_sortino_name = name

        # 更新统计卡片 - 以索提诺比率为核心
        if best_sortino_name is None:
            best_sortino_name = '基准 (完整POSITION)'

        self.stat_cards['最优策略'].setText(best_sortino_name.split('(')[0].strip())
        self.stat_cards['基准Sortino'].setText(f"{baseline_sortino:.2f}")
        self.stat_cards['最优Sortino'].setText(f"{best_sortino:.2f}")

        improvement = best_sortino - baseline_sortino
        self.stat_cards['Sortino提升'].setText(f"{improvement:+.2f}")
        if improvement > 0:
            self.stat_cards['Sortino提升'].setStyleSheet("color: #16a34a; font-size: 24px; font-weight: bold;")
        elif improvement < 0:
            self.stat_cards['Sortino提升'].setStyleSheet("color: #dc2626; font-size: 24px; font-weight: bold;")

    def _update_correlation_tab(self, result):
        """更新相关性选项卡"""
        corr_data = result['correlation_data']

        # 因子-收益相关性
        factor_corr = corr_data.get('factor_return_corr', {})
        sorted_corr = sorted(factor_corr.items(), key=lambda x: abs(x[1]), reverse=True)

        self.corr_table.setRowCount(len(sorted_corr))
        for row, (factor, corr) in enumerate(sorted_corr):
            self.corr_table.setItem(row, 0, QTableWidgetItem(factor))

            corr_item = QTableWidgetItem(f"{corr:+.4f}")
            corr_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if corr > 0.03:
                corr_item.setBackground(QBrush(QColor("#dcfce7")))
                rating = "强正相关"
            elif corr > 0:
                rating = "弱正相关"
            elif corr > -0.03:
                rating = "弱负相关"
            else:
                corr_item.setBackground(QBrush(QColor("#fee2e2")))
                rating = "强负相关"

            self.corr_table.setItem(row, 1, corr_item)
            self.corr_table.setItem(row, 2, QTableWidgetItem(rating))

        # IC分析
        ic_data = corr_data.get('ic_analysis', {})
        self.ic_table.setRowCount(len(ic_data))
        for row, (factor, ic) in enumerate(ic_data.items()):
            self.ic_table.setItem(row, 0, QTableWidgetItem(factor))
            self.ic_table.setItem(row, 1, QTableWidgetItem(f"{ic['ic_mean']:+.4f}"))
            self.ic_table.setItem(row, 2, QTableWidgetItem(f"{ic['ic_std']:.4f}"))

            ir_item = QTableWidgetItem(f"{ic['ir']:.2f}")
            ir_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if ic['ir'] > 0.5:
                ir_item.setBackground(QBrush(QColor("#dcfce7")))
            elif ic['ir'] < -0.5:
                ir_item.setBackground(QBrush(QColor("#fee2e2")))
            self.ic_table.setItem(row, 3, ir_item)

    def _update_interaction_tab(self, result):
        """更新交互效应选项卡"""
        interaction = result['interaction_data']

        text = "=" * 60 + "\n"
        text += "因子交互效应分析\n"
        text += "=" * 60 + "\n\n"

        # A3 和 A4 交互
        a3_a4 = interaction.get('a3_a4', {})
        text += "1. A3 (趋势状态) 与 A4 (ADX) 交互效应\n"
        text += "-" * 40 + "\n"
        text += f"  A3=+10 且 A4=+10: 平均次日收益 = {a3_a4.get('both_positive', 0)*100:.4f}%\n"
        text += f"  A3=+10 且 A4=-10: 平均次日收益 = {a3_a4.get('a3_only', 0)*100:.4f}%\n"
        text += f"  A3=-10 且 A4=+10: 平均次日收益 = {a3_a4.get('a4_only', 0)*100:.4f}%\n"
        text += f"  A3=-10 且 A4=-10: 平均次日收益 = {a3_a4.get('both_negative', 0)*100:.4f}%\n"
        synergy = a3_a4.get('synergy', 0)
        text += f"\n  协同效应: {synergy*100:+.4f}% "
        text += "(正值表示有增强效果)\n\n"

        # A51 效果
        a51 = interaction.get('a51', {})
        text += "2. A51 (高位惩罚) 效果分析\n"
        text += "-" * 40 + "\n"
        text += f"  A51触发时(-20): 平均次日收益 = {a51.get('triggered', 0)*100:.4f}%\n"
        text += f"  A51未触发时(0): 平均次日收益 = {a51.get('not_triggered', 0)*100:.4f}%\n"
        eff = a51.get('effectiveness', 0)
        text += f"  惩罚有效性: {eff*100:+.4f}% "
        text += "(正值表示惩罚有效)\n\n"

        # 低位机会
        low = interaction.get('low_opportunity', {})
        text += "3. A52/A53 (低位机会) 效果分析\n"
        text += "-" * 40 + "\n"
        text += f"  低位机会触发时: 平均次日收益 = {low.get('triggered', 0)*100:.4f}%\n"
        text += f"  低位机会未触发: 平均次日收益 = {low.get('not_triggered', 0)*100:.4f}%\n"
        eff = low.get('effectiveness', 0)
        text += f"  低位机会有效性: {eff*100:+.4f}%\n"

        self.interaction_text.setText(text)

    def _update_report_tab(self, result):
        """更新报告选项卡"""
        ablation = result['ablation_results']
        corr_data = result['correlation_data']
        interaction = result['interaction_data']

        baseline = ablation.get('基准 (完整POSITION)', {})
        baseline_return = baseline.get('total_return', 0)
        baseline_sortino = baseline.get('sortino_ratio', 0)

        report = "=" * 70 + "\n"
        report += f"POSITION 因子贡献度分析报告 (索提诺优化版)\n"
        report += f"指数: {result['index_name']} ({result['index_code']})\n"
        report += f"分析日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        report += "=" * 70 + "\n\n"

        # 数据概况
        report += "## 数据概况\n"
        report += f"  - 数据记录数: {result['data_info']['records']}\n"
        report += f"  - 日期范围: {result['data_info']['start_date']} ~ {result['data_info']['end_date']}\n"
        report += f"  - 买入阈值: POSITION > {self.buy_threshold.value()}\n"
        report += f"  - 卖出阈值: POSITION < {self.sell_threshold.value()}\n\n"

        # 回测结果 - 突出索提诺比率
        report += "## 回测结果对比 (按索提诺比率排序)\n"
        report += "-" * 80 + "\n"
        report += f"{'策略变体':<25} {'总收益率':>10} {'索提诺':>10} {'卡尔马':>10} {'最大回撤':>10}\n"
        report += "-" * 80 + "\n"

        # 按索提诺比率排序
        sorted_ablation = sorted(ablation.items(), key=lambda x: x[1].get('sortino_ratio', 0), reverse=True)

        for name, data in sorted_ablation:
            tr = data.get('total_return', 0)
            sortino = data.get('sortino_ratio', 0)
            calmar = data.get('calmar_ratio', 0)
            max_dd = data.get('max_drawdown', 0)
            marker = " ★" if sortino == max(d.get('sortino_ratio', 0) for d in ablation.values()) else ""
            report += f"{name:<25} {tr*100:>9.2f}% {sortino:>10.2f} {calmar:>10.2f} {max_dd*100:>9.2f}%{marker}\n"

        report += "\n"

        # 索提诺比率贡献度排名
        report += "## 因子贡献度排名 (基于索提诺比率差异)\n"
        report += "-" * 50 + "\n"

        sortino_contributions = []
        for name, data in ablation.items():
            if name != '基准 (完整POSITION)':
                contrib = baseline_sortino - data.get('sortino_ratio', 0)
                sortino_contributions.append((name, contrib, data.get('sortino_ratio', 0)))

        sortino_contributions.sort(key=lambda x: x[1], reverse=True)

        for name, contrib, sortino in sortino_contributions:
            effect = "正贡献" if contrib > 0 else "负贡献" if contrib < 0 else "无影响"
            report += f"  {name:<30}: Sortino变化 {contrib:+.2f} ({effect})\n"

        report += "\n"

        # 核心发现 - 以索提诺为核心
        report += "## 核心发现 (索提诺优化目标)\n"
        report += "-" * 50 + "\n"

        # 找索提诺最优策略
        best_sortino_name = '基准 (完整POSITION)'
        best_sortino = baseline_sortino
        for name, data in ablation.items():
            if data.get('sortino_ratio', 0) > best_sortino:
                best_sortino = data['sortino_ratio']
                best_sortino_name = name

        report += f"  1. 最高索提诺策略: {best_sortino_name}\n"
        report += f"     - 索提诺比率: {best_sortino:.2f} (基准: {baseline_sortino:.2f})\n"
        improvement = best_sortino - baseline_sortino
        report += f"     - 提升幅度: {improvement:+.2f}\n"

        # 找最低回撤策略
        best_dd_name = min(ablation.items(), key=lambda x: abs(x[1].get('max_drawdown', -1)))[0]
        best_dd = ablation[best_dd_name].get('max_drawdown', 0)
        report += f"  2. 最低回撤策略: {best_dd_name}\n"
        report += f"     - 最大回撤: {best_dd*100:.2f}%\n"

        # 相关性发现
        factor_corr = corr_data.get('factor_return_corr', {})
        if factor_corr:
            sorted_corr = sorted(factor_corr.items(), key=lambda x: x[1], reverse=True)
            best_factor = sorted_corr[0]
            report += f"  2. 预测力最强因子: {best_factor[0]} (相关系数: {best_factor[1]:+.4f})\n"

        # 交互效应发现
        a3_a4 = interaction.get('a3_a4', {})
        if a3_a4.get('synergy', 0) > 0:
            report += f"  3. A3+A4 存在协同增强效应 (+{a3_a4['synergy']*100:.4f}%)\n"
        else:
            report += f"  3. A3+A4 无明显协同效应\n"

        report += "\n"

        # 优化建议 - 以提升索提诺为目标
        report += "## 优化建议 (提升索提诺比率)\n"
        report += "-" * 50 + "\n"

        # 对索提诺有负贡献的因子（剔除后索提诺反而更高）
        negative_sortino_factors = [(n, c, s) for n, c, s in sortino_contributions if c < 0]
        if negative_sortino_factors:
            report += "  建议剔除以下因子 (剔除后索提诺更高):\n"
            for n, contrib, sortino in negative_sortino_factors:
                report += f"    - {n}: Sortino={sortino:.2f} (比基准高 {-contrib:.2f})\n"

        # 简化建议 - 看索提诺
        core_only = ablation.get('仅A3A4 (核心趋势)', {})
        core_sortino = core_only.get('sortino_ratio', 0)
        if core_sortino >= baseline_sortino * 0.9:
            report += f"\n  可考虑简化为仅使用 A3+A4 核心趋势因子:\n"
            report += f"    - 简化版 Sortino: {core_sortino:.2f}\n"
            report += f"    - 完整版 Sortino: {baseline_sortino:.2f}\n"
            report += f"    - 简化版收益: {core_only.get('total_return', 0)*100:.2f}%\n"

        report += "\n" + "=" * 70 + "\n"
        report += "报告结束\n"
        report += "=" * 70 + "\n"

        self.report_text.setText(report)

    def _draw_chart(self, chart_type):
        """绘制图表"""
        if not self.current_result:
            return

        self.figure.clear()

        if chart_type == 'equity':
            self._draw_equity_chart()
        elif chart_type == 'contribution':
            self._draw_contribution_chart()
        elif chart_type == 'correlation':
            self._draw_correlation_chart()

        self.canvas.draw()

    def _draw_equity_chart(self):
        """绘制净值曲线"""
        ablation = self.current_result['ablation_results']

        ax = self.figure.add_subplot(111)

        # 选择要显示的策略
        strategies = ['基准 (完整POSITION)', '无A2 (无流动性)', '仅A3A4 (核心趋势)']
        colors = ['#2563eb', '#10b981', '#f59e0b']

        for strategy, color in zip(strategies, colors):
            if strategy in ablation:
                equity = ablation[strategy].get('equity_curve')
                if equity is not None and len(equity) > 0:
                    ax.plot(equity['date'], equity['equity'] / 100000,
                           label=strategy, color=color, linewidth=1.5)

        ax.set_title(f'{self.current_result["index_name"]} 策略净值曲线对比', fontsize=14, fontweight='bold')
        ax.set_xlabel('日期')
        ax.set_ylabel('净值')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)

        self.figure.tight_layout()

    def _draw_contribution_chart(self):
        """绘制因子贡献度柱状图"""
        ablation = self.current_result['ablation_results']
        baseline = ablation.get('基准 (完整POSITION)', {}).get('total_return', 0)

        ax = self.figure.add_subplot(111)

        contributions = []
        for name, data in ablation.items():
            if name != '基准 (完整POSITION)' and '仅' not in name:
                contrib = baseline - data.get('total_return', 0)
                factor_name = name.replace('无', '').replace('(', '\n(').strip()
                contributions.append((factor_name, contrib * 100))

        contributions.sort(key=lambda x: x[1], reverse=True)

        names = [c[0] for c in contributions]
        values = [c[1] for c in contributions]
        colors = ['#10b981' if v > 0 else '#ef4444' for v in values]

        bars = ax.barh(names, values, color=colors)
        ax.axvline(x=0, color='#64748b', linestyle='-', linewidth=0.5)

        ax.set_title('因子贡献度分析 (剔除后收益变化)', fontsize=14, fontweight='bold')
        ax.set_xlabel('贡献度 (%)')

        # 添加数值标签
        for bar, value in zip(bars, values):
            width = bar.get_width()
            ax.annotate(f'{value:+.1f}%',
                       xy=(width, bar.get_y() + bar.get_height() / 2),
                       xytext=(3 if width >= 0 else -3, 0),
                       textcoords="offset points",
                       ha='left' if width >= 0 else 'right',
                       va='center',
                       fontsize=10)

        self.figure.tight_layout()

    def _draw_correlation_chart(self):
        """绘制相关性热图"""
        corr_data = self.current_result['correlation_data']
        matrix = corr_data.get('factor_matrix')

        if matrix is None or matrix.empty:
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5, '无相关性数据', ha='center', va='center')
            return

        ax = self.figure.add_subplot(111)

        im = ax.imshow(matrix.values, cmap='RdYlGn', aspect='auto', vmin=-1, vmax=1)

        ax.set_xticks(range(len(matrix.columns)))
        ax.set_yticks(range(len(matrix.index)))
        ax.set_xticklabels(matrix.columns)
        ax.set_yticklabels(matrix.index)

        # 添加数值标签
        for i in range(len(matrix.index)):
            for j in range(len(matrix.columns)):
                value = matrix.iloc[i, j]
                color = 'white' if abs(value) > 0.5 else 'black'
                ax.text(j, i, f'{value:.2f}', ha='center', va='center', color=color, fontsize=10)

        ax.set_title('因子间相关性矩阵', fontsize=14, fontweight='bold')

        cbar = self.figure.colorbar(im, ax=ax)
        cbar.set_label('相关系数')

        self.figure.tight_layout()

    def _export_report(self):
        """导出报告"""
        if not self.current_result:
            QMessageBox.warning(self, "提示", "请先完成分析")
            return

        filename, _ = QFileDialog.getSaveFileName(
            self, "保存报告",
            f"POSITION因子分析_{self.current_result['index_code']}_{datetime.now().strftime('%Y%m%d')}.txt",
            "文本文件 (*.txt);;所有文件 (*)"
        )

        if filename:
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(self.report_text.toPlainText())
                QMessageBox.information(self, "成功", f"报告已保存到:\n{filename}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")


def main():
    """主函数"""
    app = QApplication(sys.argv)

    # 设置应用样式
    app.setStyle('Fusion')

    window = PositionFactorAnalysisUI()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
