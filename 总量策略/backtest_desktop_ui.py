import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                            QLabel, QComboBox, QDateEdit, QPushButton, QSpinBox, QDoubleSpinBox,
                            QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView, QGroupBox,
                            QFormLayout, QSplitter, QFileDialog, QMessageBox)
from PyQt5.QtCore import Qt, QDate
from PyQt5.QtGui import QFont
from datetime import datetime, timedelta
import pickle

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from utils.technical_indicators import TechnicalIndicators

class BacktestSystem:
    def __init__(self):
        self.data_dir = os.path.join(BASE_DIR, "data")
        self.processed_dir = os.path.join(self.data_dir, "processed")
        self.stock_list = self._get_stock_list()
        self.available_indicators = [
            "MA交叉", "ADX趋势", "STDBIAS", "BASICTREND", 
            "ADX_CHANGE", "动量止损", "突破信号", "突破动量止损",
            "行业TOP10"
        ]
        
    def _get_stock_list(self):
        """获取可用的股票列表"""
        stock_files = [f.replace('_daily.pkl', '') for f in os.listdir(self.processed_dir) 
                      if f.endswith('_daily.pkl')]
        return sorted(stock_files)
    
    def load_stock_data(self, stock_code):
        """加载股票数据"""
        file_path = os.path.join(self.processed_dir, f"{stock_code}_daily.pkl")
        if os.path.exists(file_path):
            return pd.read_pickle(file_path)
        return None
    
    def generate_buy_signal(self, data, indicator):
        """根据选择的指标生成买入信号"""
        signals = pd.Series(0, index=data.index)
        
        if indicator == "MA交叉":
            # MA5上穿MA20
            signals = ((data['MA5'] > data['MA20']) & 
                      (data['MA5'].shift(1) <= data['MA20'].shift(1))).astype(int)
            
        elif indicator == "ADX趋势":
            # PDI > MDI 且 ADX > 25
            signals = ((data['PDI'] > data['MDI']) & (data['ADX'] > 25)).astype(int)
            
        elif indicator == "STDBIAS":
            # STDBIAS > 1.5
            signals = (data['STDBIAS'] > 1.5).astype(int)
            
        elif indicator == "BASICTREND":
            # BASICTREND = 1
            signals = data['BASICTREND']
            
        elif indicator == "ADX_CHANGE":
            # ADX_CHANGE = 1
            signals = data['ADX_CHANGE']
            
        elif indicator == "动量止损":
            # 收盘价上穿动量上轨
            signals = ((data['收盘'] > data['MOMENTUM_UPPER']) & 
                      (data['收盘'].shift(1) <= data['MOMENTUM_UPPER'].shift(1))).astype(int)
            
        elif indicator == "突破信号":
            # BREAKTHROUGH_SIGNAL = 1
            signals = data['BREAKTHROUGH_SIGNAL']
            
        elif indicator == "突破动量止损":
            # 收盘价上穿突破动量止损线
            signals = ((data['收盘'] > data['BREAKTHROUGH_MOMENTUM_STOP']) & 
                      (data['收盘'].shift(1) <= data['BREAKTHROUGH_MOMENTUM_STOP'].shift(1))).astype(int)
            
        elif indicator == "行业TOP10":
            # 行业在市场结构前10
            signals = data['INDUSTRY_TOP10']
            
        return signals
    
    def generate_sell_signal(self, data, indicator):
        """根据选择的指标生成卖出信号"""
        signals = pd.Series(0, index=data.index)
        
        if indicator == "MA交叉":
            # MA5下穿MA20
            signals = ((data['MA5'] < data['MA20']) & 
                      (data['MA5'].shift(1) >= data['MA20'].shift(1))).astype(int)
            
        elif indicator == "ADX趋势":
            # PDI < MDI 或 ADX < 20
            signals = ((data['PDI'] < data['MDI']) | (data['ADX'] < 20)).astype(int)
            
        elif indicator == "STDBIAS":
            # STDBIAS < -1.0
            signals = (data['STDBIAS'] < -1.0).astype(int)
            
        elif indicator == "BASICTREND":
            # BASICTREND = 0
            signals = (data['BASICTREND'] == 0).astype(int)
            
        elif indicator == "ADX_CHANGE":
            # ADX_CHANGE = 0
            signals = (data['ADX_CHANGE'] == 0).astype(int)
            
        elif indicator == "动量止损":
            # 收盘价下穿动量止损线
            signals = ((data['收盘'] < data['MOMENTUM_STOP']) & 
                      (data['收盘'].shift(1) >= data['MOMENTUM_STOP'].shift(1))).astype(int)
            
        elif indicator == "突破信号":
            # 收盘价低于前一日最低价
            signals = (data['收盘'] < data['最低'].shift(1)).astype(int)
            
        elif indicator == "突破动量止损":
            # 收盘价下穿突破动量止损线
            signals = ((data['收盘'] < data['BREAKTHROUGH_MOMENTUM_STOP']) & 
                      (data['收盘'].shift(1) >= data['BREAKTHROUGH_MOMENTUM_STOP'].shift(1))).astype(int)
            
        elif indicator == "行业TOP10":
            # 行业不在市场结构前10
            signals = (data['INDUSTRY_TOP10'] == 0).astype(int)
            
        return signals
    
    def run_backtest(self, stock_code, start_date, end_date, buy_indicator, sell_indicator, 
                    initial_capital=100000, commission_rate=0.0003, slippage=0.002):
        """运行回测"""
        # 加载股票数据
        data = self.load_stock_data(stock_code)
        if data is None:
            return None, None
        
        # 过滤日期范围
        data = data.loc[start_date:end_date]
        
        # 生成买入和卖出信号
        buy_signals = self.generate_buy_signal(data, buy_indicator)
        sell_signals = self.generate_sell_signal(data, sell_indicator)
        
        # 初始化回测结果
        positions = pd.Series(0, index=data.index)
        cash = pd.Series(initial_capital, index=data.index)
        holdings = pd.Series(0.0, index=data.index)
        portfolio_value = pd.Series(initial_capital, index=data.index)
        
        # 回测逻辑
        current_position = 0
        for i in range(1, len(data)):
            date = data.index[i]
            prev_date = data.index[i-1]
            
            # 默认继承前一天的状态
            positions[date] = current_position
            cash[date] = cash[prev_date]
            holdings[date] = holdings[prev_date]
            
            # 处理卖出信号
            if current_position > 0 and sell_signals[date] == 1:
                # 卖出所有持仓
                sell_price = data['收盘'][date] * (1 - slippage)  # 考虑滑点
                sell_value = current_position * sell_price
                commission = sell_value * commission_rate  # 手续费
                cash[date] = cash[prev_date] + sell_value - commission
                holdings[date] = 0
                current_position = 0
                positions[date] = 0
            
            # 处理买入信号
            elif current_position == 0 and buy_signals[date] == 1:
                # 全仓买入
                buy_price = data['收盘'][date] * (1 + slippage)  # 考虑滑点
                max_shares = int(cash[prev_date] / buy_price)
                if max_shares > 0:
                    buy_value = max_shares * buy_price
                    commission = buy_value * commission_rate  # 手续费
                    if buy_value + commission <= cash[prev_date]:
                        cash[date] = cash[prev_date] - buy_value - commission
                        holdings[date] = max_shares
                        current_position = max_shares
                        positions[date] = max_shares
            
            # 更新投资组合价值
            portfolio_value[date] = cash[date] + holdings[date] * data['收盘'][date]
        
        # 计算回测指标
        returns = portfolio_value.pct_change().fillna(0)
        cumulative_returns = (1 + returns).cumprod() - 1
        
        # 创建回测结果DataFrame
        results = pd.DataFrame({
            '日期': data.index,
            '收盘价': data['收盘'],
            '持仓量': positions,
            '现金': cash,
            '持仓价值': holdings * data['收盘'],
            '组合价值': portfolio_value,
            '收益率': returns,
            '累计收益率': cumulative_returns,
            '买入信号': buy_signals,
            '卖出信号': sell_signals
        })
        
        # 计算回测统计指标
        stats = self.calculate_stats(results)
        
        return results, stats
    
    def calculate_stats(self, results):
        """计算回测统计指标"""
        # 基本统计
        total_return = results['累计收益率'].iloc[-1]
        daily_returns = results['收益率']
        
        # 年化收益率 (假设一年252个交易日)
        trading_days = len(results)
        annual_return = (1 + total_return) ** (252 / trading_days) - 1
        
        # 最大回撤
        cumulative_max = results['组合价值'].cummax()
        drawdown = (results['组合价值'] - cumulative_max) / cumulative_max
        max_drawdown = drawdown.min()
        
        # 夏普比率 (假设无风险利率为3%)
        risk_free_rate = 0.03
        daily_risk_free = (1 + risk_free_rate) ** (1 / 252) - 1
        sharpe_ratio = (daily_returns.mean() - daily_risk_free) / daily_returns.std() * np.sqrt(252)
        
        # 交易统计
        buy_signals = results['买入信号']
        sell_signals = results['卖出信号']
        num_trades = buy_signals.sum()  # 假设每个买入信号都导致一次交易
        
        # 胜率计算
        trade_returns = []
        in_trade = False
        entry_price = 0
        
        for i in range(len(results)):
            if not in_trade and buy_signals.iloc[i] == 1:
                in_trade = True
                entry_price = results['收盘价'].iloc[i]
            elif in_trade and sell_signals.iloc[i] == 1:
                in_trade = False
                exit_price = results['收盘价'].iloc[i]
                trade_return = (exit_price / entry_price) - 1
                trade_returns.append(trade_return)
        
        winning_trades = sum(1 for r in trade_returns if r > 0)
        win_rate = winning_trades / len(trade_returns) if trade_returns else 0
        
        # 平均盈亏比
        avg_win = np.mean([r for r in trade_returns if r > 0]) if any(r > 0 for r in trade_returns) else 0
        avg_loss = np.mean([r for r in trade_returns if r <= 0]) if any(r <= 0 for r in trade_returns) else 0
        profit_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
        
        return {
            '总收益率': f"{total_return:.2%}",
            '年化收益率': f"{annual_return:.2%}",
            '最大回撤': f"{max_drawdown:.2%}",
            '夏普比率': f"{sharpe_ratio:.2f}",
            '交易次数': num_trades,
            '胜率': f"{win_rate:.2%}",
            '平均盈亏比': f"{profit_loss_ratio:.2f}"
        }

class MatplotlibCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super(MatplotlibCanvas, self).__init__(self.fig)

class BacktestUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.backtest_system = BacktestSystem()
        self.results = None
        self.stats = None
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle('个股回测系统')
        self.setGeometry(100, 100, 1200, 800)
        
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QHBoxLayout(central_widget)
        
        # 左侧参数面板
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # 参数设置组
        param_group = QGroupBox("回测参数设置")
        param_layout = QFormLayout()
        
        # 股票选择
        self.stock_combo = QComboBox()
        self.stock_combo.addItems(self.backtest_system.stock_list)
        self.stock_combo.currentIndexChanged.connect(self.stock_changed)
        param_layout.addRow("选择股票:", self.stock_combo)
        
        # 日期范围
        self.start_date = QDateEdit()
        self.start_date.setCalendarPopup(True)
        self.start_date.setDate(QDate(2020, 1, 1))
        
        self.end_date = QDateEdit()
        self.end_date.setCalendarPopup(True)
        self.end_date.setDate(QDate.currentDate())
        
        param_layout.addRow("开始日期:", self.start_date)
        param_layout.addRow("结束日期:", self.end_date)
        
        # 指标选择
        self.buy_indicator = QComboBox()
        self.buy_indicator.addItems(self.backtest_system.available_indicators)
        
        self.sell_indicator = QComboBox()
        self.sell_indicator.addItems(self.backtest_system.available_indicators)
        
        param_layout.addRow("买入指标:", self.buy_indicator)
        param_layout.addRow("卖出指标:", self.sell_indicator)
        
        # 初始资金
        self.initial_capital = QSpinBox()
        self.initial_capital.setRange(10000, 10000000)
        self.initial_capital.setSingleStep(10000)
        self.initial_capital.setValue(100000)
        param_layout.addRow("初始资金:", self.initial_capital)
        
        # 交易成本
        self.commission_rate = QDoubleSpinBox()
        self.commission_rate.setRange(0, 0.01)
        self.commission_rate.setSingleStep(0.0001)
        self.commission_rate.setDecimals(4)
        self.commission_rate.setValue(0.0003)
        param_layout.addRow("手续费率:", self.commission_rate)
        
        self.slippage = QDoubleSpinBox()
        self.slippage.setRange(0, 0.01)
        self.slippage.setSingleStep(0.001)
        self.slippage.setDecimals(3)
        self.slippage.setValue(0.002)
        param_layout.addRow("滑点:", self.slippage)
        
        # 运行回测按钮
        self.run_button = QPushButton("运行回测")
        self.run_button.clicked.connect(self.run_backtest)
        
        param_group.setLayout(param_layout)
        left_layout.addWidget(param_group)
        left_layout.addWidget(self.run_button)
        
        # 统计指标组
        stats_group = QGroupBox("回测统计")
        stats_layout = QFormLayout()
        
        self.total_return_label = QLabel("-")
        self.annual_return_label = QLabel("-")
        self.max_drawdown_label = QLabel("-")
        self.sharpe_ratio_label = QLabel("-")
        self.num_trades_label = QLabel("-")
        self.win_rate_label = QLabel("-")
        self.profit_loss_ratio_label = QLabel("-")
        
        stats_layout.addRow("总收益率:", self.total_return_label)
        stats_layout.addRow("年化收益率:", self.annual_return_label)
        stats_layout.addRow("最大回撤:", self.max_drawdown_label)
        stats_layout.addRow("夏普比率:", self.sharpe_ratio_label)
        stats_layout.addRow("交易次数:", self.num_trades_label)
        stats_layout.addRow("胜率:", self.win_rate_label)
        stats_layout.addRow("平均盈亏比:", self.profit_loss_ratio_label)
        
        stats_group.setLayout(stats_layout)
        left_layout.addWidget(stats_group)
        
        # 导出按钮
        self.export_button = QPushButton("导出回测结果")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        left_layout.addWidget(self.export_button)
        
        # 添加弹性空间
        left_layout.addStretch(1)
        
        # 右侧结果面板
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # 创建标签页
        self.tab_widget = QTabWidget()
        
        # 价格和信号图表
        self.price_tab = QWidget()
        price_layout = QVBoxLayout(self.price_tab)
        self.price_canvas = MatplotlibCanvas(width=5, height=4, dpi=100)
        price_layout.addWidget(self.price_canvas)
        
        # 投资组合价值图表
        self.portfolio_tab = QWidget()
        portfolio_layout = QVBoxLayout(self.portfolio_tab)
        self.portfolio_canvas = MatplotlibCanvas(width=5, height=4, dpi=100)
        portfolio_layout.addWidget(self.portfolio_canvas)
        
        # 交易明细表格
        self.trades_tab = QWidget()
        trades_layout = QVBoxLayout(self.trades_tab)
        self.trades_table = QTableWidget()
        self.trades_table.setColumnCount(6)
        self.trades_table.setHorizontalHeaderLabels(['日期', '操作', '收盘价', '持仓量', '现金', '组合价值'])
        self.trades_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        trades_layout.addWidget(self.trades_table)
        
        # 添加标签页
        self.tab_widget.addTab(self.price_tab, "价格和信号")
        self.tab_widget.addTab(self.portfolio_tab, "投资组合价值")
        self.tab_widget.addTab(self.trades_tab, "交易明细")
        
        right_layout.addWidget(self.tab_widget)
        
        # 添加左右面板到主布局
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([300, 900])
        
        main_layout.addWidget(splitter)
        
        # 初始化股票数据
        self.stock_changed()
        
    def stock_changed(self):
        """股票变更时更新日期范围"""
        stock_code = self.stock_combo.currentText()
        stock_data = self.backtest_system.load_stock_data(stock_code)
        
        if stock_data is not None:
            min_date = stock_data.index.min().date()
            max_date = stock_data.index.max().date()
            
            self.start_date.setDate(QDate(min_date.year, min_date.month, min_date.day))
            self.end_date.setDate(QDate(max_date.year, max_date.month, max_date.day))
    
    def run_backtest(self):
        """运行回测"""
        stock_code = self.stock_combo.currentText()
        start_date = self.start_date.date().toPyDate()
        end_date = self.end_date.date().toPyDate()
        buy_indicator = self.buy_indicator.currentText()
        sell_indicator = self.sell_indicator.currentText()
        initial_capital = self.initial_capital.value()
        commission_rate = self.commission_rate.value()
        slippage = self.slippage.value()
        
        # 运行回测
        self.results, self.stats = self.backtest_system.run_backtest(
            stock_code, start_date, end_date, buy_indicator, sell_indicator,
            initial_capital, commission_rate, slippage
        )
        
        if self.results is not None:
            # 更新统计指标
            self.update_stats()
            
            # 绘制图表
            self.plot_results(stock_code)
            
            # 更新交易明细
            self.update_trades_table()
            
            # 启用导出按钮
            self.export_button.setEnabled(True)
        else:
            QMessageBox.warning(self, "错误", f"无法加载股票 {stock_code} 的数据或回测失败")
    
    def update_stats(self):
        """更新统计指标"""
        if self.stats:
            self.total_return_label.setText(self.stats['总收益率'])
            self.annual_return_label.setText(self.stats['年化收益率'])
            self.max_drawdown_label.setText(self.stats['最大回撤'])
            self.sharpe_ratio_label.setText(self.stats['夏普比率'])
            self.num_trades_label.setText(str(self.stats['交易次数']))
            self.win_rate_label.setText(self.stats['胜率'])
            self.profit_loss_ratio_label.setText(self.stats['平均盈亏比'])
    
    def plot_results(self, stock_code):
        """绘制回测结果图表"""
        if self.results is None:
            return
        
        # 清除旧图表
        self.price_canvas.axes.clear()
        self.portfolio_canvas.axes.clear()
        
        # 绘制价格和信号图表
        self.price_canvas.axes.plot(self.results['日期'], self.results['收盘价'], label='收盘价')
        
        # 添加买入点
        buy_points = self.results[self.results['买入信号'] == 1]
        self.price_canvas.axes.scatter(buy_points['日期'], buy_points['收盘价'], 
                                      color='green', marker='^', s=100, label='买入信号')
        
        # 添加卖出点
        sell_points = self.results[self.results['卖出信号'] == 1]
        self.price_canvas.axes.scatter(sell_points['日期'], sell_points['收盘价'], 
                                      color='red', marker='v', s=100, label='卖出信号')
        
        self.price_canvas.axes.set_title(f'{stock_code} 回测结果')
        self.price_canvas.axes.set_xlabel('日期')
        self.price_canvas.axes.set_ylabel('价格')
        self.price_canvas.axes.legend()
        self.price_canvas.axes.grid(True)
        self.price_canvas.fig.tight_layout()
        self.price_canvas.draw()
        
        # 绘制投资组合价值图表
        self.portfolio_canvas.axes.plot(self.results['日期'], self.results['组合价值'], color='orange')
        self.portfolio_canvas.axes.set_title('投资组合价值变化')
        self.portfolio_canvas.axes.set_xlabel('日期')
        self.portfolio_canvas.axes.set_ylabel('价值')
        self.portfolio_canvas.axes.grid(True)
        self.portfolio_canvas.fig.tight_layout()
        self.portfolio_canvas.draw()
    
    def update_trades_table(self):
        """更新交易明细表格"""
        if self.results is None:
            return
        
        # 获取交易记录
        trade_details = self.results[(self.results['买入信号'] == 1) | (self.results['卖出信号'] == 1)]
        
        # 清空表格
        self.trades_table.setRowCount(0)
        
        # 填充表格
        for i, (_, row) in enumerate(trade_details.iterrows()):
            self.trades_table.insertRow(i)
            
            # 日期
            date_item = QTableWidgetItem(row['日期'].strftime('%Y-%m-%d'))
            self.trades_table.setItem(i, 0, date_item)
            
            # 操作
            operation = '买入' if row['买入信号'] == 1 else '卖出'
            operation_item = QTableWidgetItem(operation)
            self.trades_table.setItem(i, 1, operation_item)
            
            # 收盘价
            price_item = QTableWidgetItem(f"{row['收盘价']:.2f}")
            self.trades_table.setItem(i, 2, price_item)
            
            # 持仓量
            position_item = QTableWidgetItem(f"{int(row['持仓量'])}")
            self.trades_table.setItem(i, 3, position_item)
            
            # 现金
            cash_item = QTableWidgetItem(f"{row['现金']:.2f}")
            self.trades_table.setItem(i, 4, cash_item)
            
            # 组合价值
            value_item = QTableWidgetItem(f"{row['组合价值']:.2f}")
            self.trades_table.setItem(i, 5, value_item)
    
    def export_results(self):
        """导出回测结果"""
        if self.results is None:
            return
        
        stock_code = self.stock_combo.currentText()
        file_name, _ = QFileDialog.getSaveFileName(
            self, "导出回测结果", f"{stock_code}_backtest_results.csv", "CSV文件 (*.csv)"
        )
        
        if file_name:
            self.results.to_csv(file_name, index=False)
            QMessageBox.information(self, "导出成功", f"回测结果已导出到 {file_name}")

def main():
    app = QApplication(sys.argv)
    window = BacktestUI()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main() 