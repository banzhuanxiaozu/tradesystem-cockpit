import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from datetime import datetime, timedelta
from tqdm import tqdm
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
    
    def plot_backtest_results(self, stock_code, results):
        """绘制回测结果图表"""
        if results is None or results.empty:
            return None
        
        # 创建Plotly图表
        fig = go.Figure()
        
        # 添加股票价格
        fig.add_trace(go.Scatter(
            x=results['日期'],
            y=results['收盘价'],
            mode='lines',
            name='收盘价',
            line=dict(color='royalblue')
        ))
        
        # 添加买入点
        buy_points = results[results['买入信号'] == 1]
        fig.add_trace(go.Scatter(
            x=buy_points['日期'],
            y=buy_points['收盘价'],
            mode='markers',
            name='买入信号',
            marker=dict(color='green', size=10, symbol='triangle-up')
        ))
        
        # 添加卖出点
        sell_points = results[results['卖出信号'] == 1]
        fig.add_trace(go.Scatter(
            x=sell_points['日期'],
            y=sell_points['收盘价'],
            mode='markers',
            name='卖出信号',
            marker=dict(color='red', size=10, symbol='triangle-down')
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=f'{stock_code} 回测结果',
            xaxis_title='日期',
            yaxis_title='价格',
            legend=dict(x=0, y=1, traceorder='normal'),
            template='plotly_white'
        )
        
        # 添加第二个子图：投资组合价值
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=results['日期'],
            y=results['组合价值'],
            mode='lines',
            name='组合价值',
            line=dict(color='orange')
        ))
        
        # 设置第二个图表布局
        fig2.update_layout(
            title='投资组合价值变化',
            xaxis_title='日期',
            yaxis_title='价值',
            template='plotly_white'
        )
        
        return fig, fig2

def main():
    st.set_page_config(page_title="个股回测系统", layout="wide")
    
    st.title("个股回测系统")
    st.write("基于技术指标和市场结构的个股回测系统")
    
    # 初始化回测系统
    backtest_system = BacktestSystem()
    
    # 侧边栏 - 回测参数设置
    st.sidebar.header("回测参数设置")
    
    # 选择股票
    stock_code = st.sidebar.selectbox("选择股票", backtest_system.stock_list)
    
    # 加载股票数据以获取可用日期范围
    stock_data = backtest_system.load_stock_data(stock_code)
    if stock_data is not None:
        min_date = stock_data.index.min().date()
        max_date = stock_data.index.max().date()
        
        # 设置日期范围
        start_date = st.sidebar.date_input("开始日期", min_date, min_value=min_date, max_value=max_date)
        end_date = st.sidebar.date_input("结束日期", max_date, min_value=min_date, max_value=max_date)
        
        # 选择买入和卖出指标
        buy_indicator = st.sidebar.selectbox("买入指标", backtest_system.available_indicators)
        sell_indicator = st.sidebar.selectbox("卖出指标", backtest_system.available_indicators)
        
        # 设置初始资金
        initial_capital = st.sidebar.number_input("初始资金", min_value=10000, value=100000, step=10000)
        
        # 设置交易成本
        commission_rate = st.sidebar.number_input("手续费率", min_value=0.0, max_value=0.01, value=0.0003, format="%.4f")
        slippage = st.sidebar.number_input("滑点", min_value=0.0, max_value=0.01, value=0.002, format="%.4f")
        
        # 运行回测按钮
        if st.sidebar.button("运行回测"):
            with st.spinner("正在运行回测..."):
                results, stats = backtest_system.run_backtest(
                    stock_code, start_date, end_date, buy_indicator, sell_indicator,
                    initial_capital, commission_rate, slippage
                )
                
                if results is not None:
                    # 显示回测统计指标
                    st.header("回测统计")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("总收益率", stats['总收益率'])
                        st.metric("年化收益率", stats['年化收益率'])
                    with col2:
                        st.metric("最大回撤", stats['最大回撤'])
                        st.metric("夏普比率", stats['夏普比率'])
                    with col3:
                        st.metric("交易次数", stats['交易次数'])
                        st.metric("胜率", stats['胜率'])
                        st.metric("平均盈亏比", stats['平均盈亏比'])
                    
                    # 绘制回测结果图表
                    fig1, fig2 = backtest_system.plot_backtest_results(stock_code, results)
                    st.plotly_chart(fig1, use_container_width=True)
                    st.plotly_chart(fig2, use_container_width=True)
                    
                    # 显示交易明细
                    st.header("交易明细")
                    trade_details = results[(results['买入信号'] == 1) | (results['卖出信号'] == 1)]
                    trade_details['操作'] = np.where(trade_details['买入信号'] == 1, '买入', '卖出')
                    st.dataframe(trade_details[['日期', '操作', '收盘价', '持仓量', '现金', '组合价值']])
                    
                    # 提供下载回测结果的选项
                    csv = results.to_csv(index=False)
                    st.download_button(
                        label="下载回测结果",
                        data=csv,
                        file_name=f"{stock_code}_backtest_results.csv",
                        mime="text/csv"
                    )
                else:
                    st.error(f"无法加载股票 {stock_code} 的数据或回测失败")
    else:
        st.error(f"无法加载股票 {stock_code} 的数据")

if __name__ == "__main__":
    main() 