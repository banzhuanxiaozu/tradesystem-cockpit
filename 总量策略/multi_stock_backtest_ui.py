import os
import sys
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import traceback
import copy
import concurrent.futures # Added for parallel processing
import functools # Added (might be needed indirectly or for future use)
import re

# 导入性能优化模块
try:
    from performance_optimizer import (
        BacktestPerformanceOptimizer, 
        MemoryMonitor, 
        ChartOptimizer, 
        DataFrameOptimizer,
        create_optimized_executor_manager,
        PERFORMANCE_CONFIG
    )
    PERFORMANCE_OPTIMIZATION_AVAILABLE = True
except ImportError:
    print("性能优化模块未找到，将使用标准模式")
    PERFORMANCE_OPTIMIZATION_AVAILABLE = False

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QLabel, 
    QLineEdit, QComboBox, QPushButton, QTextEdit, QGroupBox, QWidget, 
    QTableWidget, QTableWidgetItem, QMessageBox, QSplitter, QCheckBox,
    QListWidget, QProgressDialog, QFileDialog, QGridLayout, QDialog,
    QTabWidget, QDateEdit, QHeaderView
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject, QMutex, QDate
from PyQt6.QtGui import QColor, QBrush, QFont, QIcon
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from ui_scaling import apply_screen_scaling
import logging.handlers
from matplotlib.widgets import Button
from matplotlib.widgets import TextBox

# 导入单股票回测UI类
from simple_backtest_ui import BacktestUI, BacktestSystem, NumericTableItem

# 导入市场指标类，用于获取股票名称和行业信息
from utils.market_indicators import MarketIndicators

# 导入技术指标类，用于自动发现可用指标
from utils.technical_indicators import TechnicalIndicators

# 导入调试器模块
from backtest_debugger import BacktestDebugger, DebuggerManager

# 配置日志
logger = logging.getLogger("multi_stock_backtest")
# 避免重复添加处理器，导致日志重复
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)

    file_handler = logging.handlers.RotatingFileHandler(
        "backtest_log.txt", maxBytes=10485760, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

# 辅助函数：解析字符串格式的统计数据
def _parse_stat(value_str, is_percentage=False, is_ratio=False):
    """解析回测返回的字符串统计值 (如 '10.5%', '1.2', 'N/A') 为 float."""
    if value_str is None or value_str == 'N/A' or value_str == '':
        return np.nan # 使用 NaN 表示无效或缺失值
    try:
        # 移除百分号并转换
        if isinstance(value_str, str):
            cleaned_str = value_str.replace('%', '').strip()
            value = float(cleaned_str)
        elif isinstance(value_str, (int, float, np.number)):
             value = float(value_str)
        else:
            return np.nan #无法处理的类型

        # 如果是百分比，除以100
        if is_percentage:
            value /= 100.0
        return value
    except ValueError:
        logger.warning(f"无法解析统计值: {value_str}")
        return np.nan # 解析失败返回 NaN

# === Helper function for parallel backtesting (Place outside the class) ===
def _get_available_stock_indicators():
    """
    获取股票数据文件中的所有可用指标列名
    """
    try:
        import os
        import pandas as pd
        import glob
        
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 首先尝试从processed目录获取
        processed_dir = os.path.join(current_dir, "data", "processed")
        processed_files = glob.glob(os.path.join(processed_dir, "*_daily.pkl"))
        
        # 如果processed目录有文件，使用processed文件
        if processed_files:
            sample_file = processed_files[0]
        else:
            # 否则尝试cache目录
            cache_dir = os.path.join(current_dir, "data", "cache")
            cache_files = glob.glob(os.path.join(cache_dir, "*_cache.pkl"))
            if cache_files:
                sample_file = cache_files[0]
            else:
                print("没有找到股票数据文件")
                return []
        
        try:
            df = pd.read_pickle(sample_file)
            if df is not None and not df.empty:
                # 过滤掉一些基本列名，只保留技术指标
                exclude_cols = ['日期', 'date']
                available_cols = [col for col in df.columns if col not in exclude_cols]
                
                # 按字母顺序排列
                available_cols.sort()
                
                print(f"从 {sample_file} 获取到 {len(available_cols)} 个指标")
                return available_cols
        except Exception as e:
            print(f"读取样本文件失败: {e}")
            
        return []
    except Exception as e:
        print(f"获取股票指标列名失败: {e}")
        return []

def _get_stock_industry(stock_code):
    """
    获取股票的行业信息
    参考 analyze_market_structure.py 中的 get_industry_data 函数
    """
    try:
        import os
        import pandas as pd
        
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 首先尝试从缓存的行业数据文件获取
        industry_file = os.path.join(current_dir, "data", "industry", "sw_industry_stocks.pkl")
        if os.path.exists(industry_file):
            try:
                industry_df = pd.read_pickle(industry_file)
                stock_code_normalized = str(stock_code).zfill(6)
                
                row = industry_df[industry_df['代码'] == stock_code_normalized]
                if not row.empty:
                    return row.iloc[0]['行业']
            except Exception as e:
                print(f"从缓存行业文件获取信息失败: {e}")
        
        # 如果缓存文件不存在或获取失败，直接从Excel文件获取
        excel_file = os.path.join(current_dir, "data", "全部A股.xlsx")
        if os.path.exists(excel_file):
            try:
                df = pd.read_excel(excel_file)
                
                # 处理股票代码格式，参考 analyze_market_structure.py 的处理方式
                df['证券代码'] = df['证券代码'].astype(str)
                df['代码'] = df['证券代码'].str.replace(r'\.\w+$', '', regex=True)
                df['代码'] = df['代码'].astype(str).str.zfill(6)
                
                stock_code_normalized = str(stock_code).zfill(6)
                row = df[df['代码'] == stock_code_normalized]
                
                if not row.empty:
                    # 返回申万二级行业
                    return row.iloc[0]['申万二级行业']
            except Exception as e:
                print(f"从Excel文件获取行业信息失败: {e}")
        
        # 如果都没有找到，返回None
        return None
    except Exception as e:
        print(f"获取股票{stock_code}行业信息失败: {e}")
        return None

def _load_market_structure_data():
    """
    加载市场结构数据，包括总量和行业数据
    """
    import os
    import pandas as pd
    
    try:
        # 获取市场结构文件路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        market_structure_file = os.path.join(current_dir, "data", "market_structure", "daily_market_structure.pkl")
        
        if os.path.exists(market_structure_file):
            market_data = pd.read_pickle(market_structure_file)
            market_data['date'] = pd.to_datetime(market_data['date'])
            market_data.set_index('date', inplace=True)
            return market_data
        else:
            print(f"市场结构文件不存在: {market_structure_file}")
            return None
    except Exception as e:
        print(f"加载市场结构数据失败: {e}")
        return None

def _check_market_conditions(market_data, date, market_conditions):
    """
    检查总量条件是否满足
    
    Args:
        market_data: 市场结构数据
        date: 当前日期
        market_conditions: 总量条件列表
    """
    if not market_conditions or market_data is None:
        return True
    
    try:
        # 查找当前日期的数据
        if date not in market_data.index:
            return False
        
        row = market_data.loc[date]
        
        for condition in market_conditions:
            indicator1 = condition.get('indicator1', '')
            condition_type = condition.get('condition', '')
            use_value = condition.get('use_value', False)
            value = condition.get('value', 0)
            
            if indicator1 == 'high_liquidity_stability':
                current_value = row.get('high_liquidity_stability', 0)
                
                if condition_type == "大于" and not (current_value > value):
                    return False
                elif condition_type == "小于" and not (current_value < value):
                    return False
                elif condition_type == "等于" and not (current_value == value):
                    return False
                elif condition_type == "大于等于" and not (current_value >= value):
                    return False
                elif condition_type == "小于等于" and not (current_value <= value):
                    return False
            elif indicator1 == 'trend_liquidity_ratio_compass':
                current_value = row.get('trend_liquidity_ratio_compass', 0)
                
                if condition_type == "大于" and not (current_value > value):
                    return False
                elif condition_type == "小于" and not (current_value < value):
                    return False
                elif condition_type == "等于" and not (current_value == value):
                    return False
                elif condition_type == "大于等于" and not (current_value >= value):
                    return False
                elif condition_type == "小于等于" and not (current_value <= value):
                    return False
            elif indicator1 == 'trend_liquidity_ratio':
                current_value = row.get('trend_liquidity_ratio', 0)
                
                if condition_type == "大于" and not (current_value > value):
                    return False
                elif condition_type == "小于" and not (current_value < value):
                    return False
                elif condition_type == "等于" and not (current_value == value):
                    return False
                elif condition_type == "大于等于" and not (current_value >= value):
                    return False
                elif condition_type == "小于等于" and not (current_value <= value):
                    return False
            elif indicator1 == 'absolute_winter':
                current_value = row.get('absolute_winter', 0)
                
                if condition_type == "大于" and not (current_value > value):
                    return False
                elif condition_type == "小于" and not (current_value < value):
                    return False
                elif condition_type == "等于" and not (current_value == value):
                    return False
                elif condition_type == "大于等于" and not (current_value >= value):
                    return False
                elif condition_type == "小于等于" and not (current_value <= value):
                    return False
            elif indicator1 == 'market_weekly_adx_ratio':
                current_value = row.get('market_weekly_adx_ratio', 0)
                
                if condition_type == "大于" and not (current_value > value):
                    return False
                elif condition_type == "小于" and not (current_value < value):
                    return False
                elif condition_type == "等于" and not (current_value == value):
                    return False
                elif condition_type == "大于等于" and not (current_value >= value):
                    return False
                elif condition_type == "小于等于" and not (current_value <= value):
                    return False
        
        return True
    except Exception as e:
        print(f"检查总量条件失败: {e}")
        return False

def _check_industry_conditions(market_data, date, stock_industry, industry_conditions):
    """
    检查行业条件是否满足
    
    Args:
        market_data: 市场结构数据
        date: 当前日期
        stock_industry: 股票所属行业
        industry_conditions: 行业条件列表
    """
    if not industry_conditions or market_data is None or not stock_industry:
        return True
    
    try:
        
        # 查找当前日期的数据
        if date not in market_data.index:
            return False
        
        row = market_data.loc[date]
        
        for condition in industry_conditions:
            indicator1 = condition.get('indicator1', '')
            condition_type = condition.get('condition', '')
            use_value = condition.get('use_value', False)
            value = condition.get('value', 0)
            
            if indicator1 == 'industry_durations':
                industry_durations = row.get('industry_durations', {})
                current_value = industry_durations.get(stock_industry, 0)
            elif indicator1 == 'industry_crowding':
                industry_crowding = row.get('industry_crowding', {})
                current_value = industry_crowding.get(stock_industry, 1.0)  # 默认高拥挤度
            elif indicator1 == 'industry_trend_crowding':
                industry_trend_crowding = row.get('industry_trend_crowding', {})
                current_value = industry_trend_crowding.get(stock_industry, 1.0)  # 默认高拥挤度
            elif indicator1 == 'industry_amounts':
                industry_amounts = row.get('industry_amounts', {})
                current_value = industry_amounts.get(stock_industry, 0)
            elif indicator1 == 'industry_trend_liquidity_rank':
                # 趋势流动性排名，基于industry_amounts计算实时排名（资金流入越多排名越好）
                industry_amounts = row.get('industry_amounts', {})
                if industry_amounts and stock_industry in industry_amounts:
                    # 将行业按资金量排序，资金流入越多排名越靠前（数值越小）
                    sorted_industries = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
                    # 找到当前股票行业的排名（从1开始）
                    for rank, (industry, amount) in enumerate(sorted_industries, 1):
                        if industry == stock_industry:
                            current_value = rank
                            break
                    else:
                        current_value = 999  # 如果没找到，给予最低排名
                else:
                    current_value = 999  # 默认高排名（低排名更好）
            else:
                continue
            
            
            if condition_type == "大于" and not (current_value > value):
                return False
            elif condition_type == "小于" and not (current_value < value):
                return False
            elif condition_type == "等于" and not (current_value == value):
                return False
            elif condition_type == "大于等于" and not (current_value >= value):
                return False
            elif condition_type == "小于等于" and not (current_value <= value):
                return False
        
        return True
    except Exception as e:
        print(f"检查行业条件失败: {e}")
        return False

def _run_single_stock_backtest_task(params):
    """
    独立的回测任务函数，用于并行处理。
    接收一个包含所有必要参数的字典。
    """
    # Imports needed within the parallel process
    import pandas as pd
    import numpy as np
    import traceback
    from simple_backtest_ui import BacktestSystem # Import inside task
    # Need _parse_stat, assuming it's defined globally in the main script
    # If not, it needs to be passed or redefined here.
    # Assuming _parse_stat is accessible globally or passed via params if needed.
    # Let's assume it's globally accessible for now based on original structure.
    # from multi_stock_backtest_ui import _parse_stat # This might cause circular import issues if run as script

    stock_code = params['stock_code']
    start_date_str = params['start_date_str']
    end_date_str = params['end_date_str']
    market_conditions = params.get('market_conditions', [])  # 新增：总量条件
    industry_conditions = params.get('industry_conditions', [])  # 新增：行业条件
    buy_conditions = params['buy_conditions']
    buy_logic = params.get('buy_logic', 'OR')  # 新增：买入条件逻辑
    sell_conditions = params['sell_conditions']  # 保留以兼容旧代码
    stop_loss_conditions = params.get('stop_loss_conditions', [])  # 新增：止损条件
    take_profit_conditions = params.get('take_profit_conditions', [])  # 新增：止盈条件
    stop_loss_logic = params.get('stop_loss_logic', 'OR')  # 新增：止损条件逻辑
    take_profit_logic = params.get('take_profit_logic', 'OR')  # 新增：止盈条件逻辑
    sell_combine_method = params['sell_combine_method']
    initial_capital = params['initial_capital']
    commission_rate = params['commission_rate']
    slippage = params['slippage']
    stamp_duty_rate = params['stamp_duty_rate']
    data_dir = params['data_dir']
    debug_mode_enabled = params.get('debug_mode_enabled', False)  # 新增：调试模式设置
    
    # 创建调试器实例（如果启用调试模式）
    debugger = None
    if debug_mode_enabled:
        from backtest_debugger import BacktestDebugger
        debugger = BacktestDebugger(stock_code, debug_mode_enabled)

    try:
        # 性能优化：优先使用预加载的数据，否则创建BacktestSystem实例
        preloaded_data = params.get('preloaded_data', None)
        
        if preloaded_data is not None:
            stock_data = preloaded_data.copy()  # 使用预加载的数据
            # print(f"使用预加载数据: {stock_code}")  # 注释以提升性能
        else:
            # 为每个进程创建独立的 BacktestSystem 实例
            backtest_instance = BacktestSystem()
            # print(f"独立加载股票数据: {stock_code}")  # 注释以提升性能
            stock_data = backtest_instance.load_stock_data(stock_code)
        
        if stock_data is None or len(stock_data) == 0:
            return stock_code, f"无法加载股票 {stock_code} 的数据"

        try:
            start_date = pd.to_datetime(start_date_str)
            end_date = pd.to_datetime(end_date_str)
        except ValueError:
             return stock_code, "无效的日期格式"

        filtered_data = stock_data[(stock_data.index >= start_date) &
                                   (stock_data.index <= end_date)].copy()

        if len(filtered_data) == 0:
            return stock_code, f"股票 {stock_code} 在指定日期范围内没有数据"

        # --- 不再根据浮盈浮亏条件选择路径，统一使用 _run_backtest_with_floating_pnl ---
        # has_floating_pnl_conditions = False
        # for condition in sell_conditions:
        #     if condition.get('indicator1') in ['浮盈超过', '浮亏超过'] or condition.get('condition') == '百分比条件':
        #         has_floating_pnl_conditions = True
        #         break

        # if has_floating_pnl_conditions:
        #     # 使用自定义的浮盈浮亏回测逻辑
        #     result_tuple = _run_backtest_with_floating_pnl(
        #         stock_code, stock_data, start_date, end_date,
        #         buy_conditions, sell_conditions,
        #         initial_capital, commission_rate, slippage, stamp_duty_rate
        #     )
        # else:
        #     # --- 根据买入条件数量选择回测方法 ---
        #     if len(buy_conditions) > 1:
        #          result_tuple = backtest_instance.run_backtest_multi_condition(
        #              stock_code,
        #              start_date_str,
        #              end_date_str,
        #              buy_conditions,
        #              "AND (所有条件都满足)",
        #              sell_conditions,
        #              sell_combine_method,
        #              initial_capital=initial_capital,
        #              commission_rate=commission_rate,
        #              slippage=slippage,
        #              stamp_duty_rate=stamp_duty_rate
        #          )
        #     else:
        #         single_buy_condition = buy_conditions[0] if buy_conditions else {}
        #         buy_indicator1 = single_buy_condition.get('indicator1', '')
        #         buy_condition = single_buy_condition.get('condition', '')
        #         buy_indicator2 = single_buy_condition.get('indicator2', '')
        #         buy_use_value = single_buy_condition.get('use_value', False)
        #         buy_value = single_buy_condition.get('value', 0)

        #         result_tuple = backtest_instance.run_backtest(
        #             stock_code,
        #             start_date_str,
        #             end_date_str,
        #             buy_indicator1, buy_condition, buy_indicator2, buy_use_value, buy_value,
        #             sell_conditions,
        #             sell_combine_method,
        #             initial_capital=initial_capital,
        #             commission_rate=commission_rate,
        #             slippage=slippage,
        #             stamp_duty_rate=stamp_duty_rate
        #         )

        # 根据策略类型选择回测函数
        strategy_type = params.get('strategy_type', 'floating_pnl')
        print(f"[DEBUG] {stock_code}: 使用策略类型 = {strategy_type}")
        
        if strategy_type == 'optimized_strategy':
            # 使用优化保证盈利策略
            result_tuple = _run_backtest_with_optimized_strategy(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic
            )
        elif strategy_type == 'advanced_strategy':
            # 使用高级保证盈利策略
            result_tuple = _run_backtest_with_advanced_strategy(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic
            )
        elif strategy_type == 'ma30_strategy':
            # 使用MA30保证盈利策略
            result_tuple = _run_backtest_with_ma30_strategy(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic
            )
        elif strategy_type == 'startup_ma30_strategy':
            # 使用启动突破+MA30策略
            result_tuple = _run_backtest_with_startup_ma30_strategy(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic, debugger
            )
        elif strategy_type == 'startup_ma30_test1_strategy':
            # 使用启动突破+MA30策略(测试版1-无回撤)
            result_tuple = _run_backtest_with_startup_ma30_test1_strategy(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic, debugger
            )
        elif strategy_type == 'third_high_previous_peak_strategy':
            # 使用第三次创新高-前高买入策略
            result_tuple = _run_backtest_with_third_high_previous_peak_strategy(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic, debugger
            )
        elif strategy_type == 'third_high_test1_strategy':
            # 使用第三次创新高-前高买入策略(测试版1-无回撤)
            result_tuple = _run_backtest_with_third_high_test1_strategy(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic, debugger
            )
        elif strategy_type == 'third_high_test2_strategy':
            # 使用第三次创新高-前高买入策略(测试版2-动量止损TEST1)
            result_tuple = _run_backtest_with_third_high_test2_strategy(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic, debugger
            )
        elif strategy_type == 'third_high_test3_strategy':
            # 使用第三次创新高-前高买入策略(测试版3)
            result_tuple = _run_backtest_with_third_high_test3_strategy(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic, debugger
            )
        elif strategy_type == 'pullback_signal_strategy':
            # 使用回踩信号策略
            result_tuple = _run_backtest_with_pullback_signal_strategy(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic
            )
        else:
            # 使用原有的浮盈浮亏策略
            print(f"[DEBUG] {stock_code}: 调用 _run_backtest_with_floating_pnl 策略，调试器={debugger is not None}")
            result_tuple = _run_backtest_with_floating_pnl(
                stock_code, stock_data, start_date, end_date,
                market_conditions, industry_conditions, buy_conditions, stop_loss_conditions, take_profit_conditions,
                initial_capital, commission_rate, slippage, stamp_duty_rate,
                buy_logic, stop_loss_logic, take_profit_logic, debugger
            )

        # --- 处理回测结果 ---
        if result_tuple and len(result_tuple) == 3:
            results_df, stats_dict, trade_log_df = result_tuple

            # Need _parse_stat. If it's not global, this will fail.
            # Assuming _parse_stat is accessible
            # Define _parse_stat locally if needed:
            def _parse_stat_local(value_str, is_percentage=False, is_ratio=False):
                if value_str is None or value_str == 'N/A' or value_str == '':
                    return np.nan
                try:
                    if isinstance(value_str, str):
                        cleaned_str = value_str.replace('%', '').strip()
                        value = float(cleaned_str)
                    elif isinstance(value_str, (int, float, np.number)):
                        value = float(value_str)
                    else:
                        return np.nan
                    if is_percentage:
                        value /= 100.0
                    return value
                except ValueError:
                    # Log this error? Maybe return it?
                    return np.nan

            processed_result = {}
            if not isinstance(results_df, pd.DataFrame) or not isinstance(stats_dict, dict):
                 return stock_code, f"股票 {stock_code} 的回测结果格式无效"

            if '组合价值' in results_df.columns and not results_df['组合价值'].empty:
                equity_curve = pd.DataFrame({
                    'date': results_df.index,
                    'portfolio_value': results_df['组合价值']
                })
                equity_curve.set_index('date', inplace=True)
                processed_result['equity_curve'] = equity_curve
                processed_result['final_portfolio'] = float(equity_curve['portfolio_value'].iloc[-1])
            else:
                processed_result['equity_curve'] = pd.DataFrame({'portfolio_value': [initial_capital]}, index=[pd.to_datetime(start_date_str)])
                processed_result['final_portfolio'] = float(initial_capital)

            total_return = _parse_stat_local(stats_dict.get('总收益率'), is_percentage=True)
            annual_return = _parse_stat_local(stats_dict.get('年化收益率'), is_percentage=True)
            max_drawdown = _parse_stat_local(stats_dict.get('最大回撤'), is_percentage=True)
            sharpe_ratio = _parse_stat_local(stats_dict.get('夏普比率'))
            total_trades = int(stats_dict.get('交易次数', 0))
            win_rate = _parse_stat_local(stats_dict.get('胜率'), is_percentage=True)
            avg_profit_pct = _parse_stat_local(stats_dict.get('平均盈利(%)'), is_percentage=True)
            avg_loss_pct = _parse_stat_local(stats_dict.get('平均亏损(%)'), is_percentage=True)
            profit_loss_ratio = _parse_stat_local(stats_dict.get('平均盈亏比'), is_ratio=True)

            processed_result['total_return'] = total_return if not np.isnan(total_return) else 0.0
            processed_result['annual_return'] = annual_return if not np.isnan(annual_return) else 0.0
            processed_result['max_drawdown'] = max_drawdown if not np.isnan(max_drawdown) else 0.0
            processed_result['sharpe_ratio'] = sharpe_ratio if not np.isnan(sharpe_ratio) else 0.0
            processed_result['total_trades'] = total_trades
            processed_result['win_rate'] = win_rate if not np.isnan(win_rate) else 0.0

            if not np.isnan(win_rate) and total_trades > 0:
               processed_result['winning_trades'] = int(round(total_trades * win_rate))
            else:
               processed_result['winning_trades'] = 0

            processed_result['trade_stats'] = {
                'avg_profit': avg_profit_pct if not np.isnan(avg_profit_pct) else 0.0,
                'avg_loss': avg_loss_pct if not np.isnan(avg_loss_pct) else 0.0,
                'profit_loss_ratio': profit_loss_ratio if not np.isnan(profit_loss_ratio) else 0.0,
                'max_profit': 0.0 # Assuming max_profit is not calculated by backtest system
            }
            processed_result['stock_code'] = stock_code
            processed_result['success'] = True
            processed_result['initial_capital'] = initial_capital
            processed_result['commission_rate'] = commission_rate
            processed_result['stamp_duty_rate'] = stamp_duty_rate
            processed_result['trade_log'] = trade_log_df
            
            # 添加调试器数据（如果有）
            if debugger and debugger.enable_debug:
                print(f"[DEBUG] {stock_code}: 收集调试数据，记录数={len(debugger.debug_records)}")
                processed_result['debug_data'] = {
                    'daily_records': debugger.daily_records,
                    'debug_records': debugger.debug_records,
                    'enable_debug': debugger.enable_debug
                }
            else:
                print(f"[DEBUG] {stock_code}: 调试器未启用或不存在")

            return stock_code, processed_result

        elif result_tuple:
             if len(result_tuple) == 2:
                 results_df, stats_dict = result_tuple
                 if results_df is None and stats_dict is None:
                     return stock_code, f"股票 {stock_code} 回测无结果 (可能无交易)"
                 else:
                     return stock_code, f"股票 {stock_code} 回测返回旧格式结果"
             else:
                 return stock_code, f"股票 {stock_code} 回测返回未知格式"
        else:
             return stock_code, f"股票 {stock_code} 回测未能成功执行"

    except Exception as e:
        error_msg = f"回测股票 {stock_code} 时在并行任务中出错: {str(e)}\n{traceback.format_exc()}"
        return stock_code, error_msg


def _run_backtest_with_advanced_strategy(stock_code, data, start_date, end_date,
                                        market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                        slippage, stamp_duty_rate, buy_logic="OR"):
    """
    高级策略回测函数，实现保证盈利策略
    
    策略逻辑：
    1. 33信号买入，记录成本价
    2. 每天计算保证盈利价格：第二天价格涨到多少时，卖出一半能让成本降到MA50*0.98
    3. 止损条件：收盘价低于动量止损（在未触发保证盈利前）
    4. 跟踪止盈：触发保证盈利后，收盘价低于MA50*0.98时清仓
    """
    import pandas as pd
    import numpy as np
    
    # print(f"\n使用高级保证盈利策略回测: {stock_code}")  # 注释以提升性能
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 确保必要指标存在
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        print(f"警告: 缺少必要指标 {missing_indicators}，无法执行高级策略")
        return None, None, None
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 生成买入信号（包含总量和行业条件检查）
    buy_signals = _generate_signals_with_market_conditions(data, market_conditions, industry_conditions, buy_conditions, buy_logic, market_data, stock_industry, debugger)
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    executed_buy_signals = pd.Series(0, index=data.index)
    executed_sell_signals = pd.Series(0, index=data.index)
    
    # 交易记录
    trades = []
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    
    # 策略状态变量
    has_triggered_profit_guarantee = False  # 是否已触发保证盈利策略
    profit_guarantee_price = 0              # 保证盈利价格
    profit_guarantee_date = None            # 保证盈利触发日期
    max_gain_during_holding = 0.0           # 持仓期间最大浮盈
    max_loss_during_holding = 0.0           # 持仓期间最大浮亏
    max_price_during_holding = 0            # 持仓期间最高价
    min_price_during_holding = float('inf')  # 持仓期间最低价，初始化为无穷大
    
    # 新增：记录交易过程的变量
    current_trade_stages = []  # 记录当前交易的各个阶段
    
    # print(f"数据范围: {data.index[0]} 到 {data.index[-1]}")  # 注释以提升性能
    
    # 回测主循环
    for i, date in enumerate(data.index):
        if i == 0:
            positions[date] = 0
            cash[date] = initial_capital
            holdings[date] = 0
            portfolio_value[date] = initial_capital
            continue
        
        prev_date = data.index[i-1]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        current_ma30 = data.loc[date, 'MA30']
        current_ma50 = data.loc[date, 'MA50'] if 'MA50' in data.columns else data.loc[date, 'MA30']  # 兼容性处理
        current_momentum_stop = data.loc[date, 'BREAKTHROUGH_MOMENTUM_STOP']
        
        # 默认继承前一天状态
        positions[date] = positions[prev_date]
        cash[date] = cash[prev_date]
        current_position = positions[prev_date]
        
        # 如果有持仓，更新浮盈浮亏和价格跟踪
        if current_position > 0 and current_buy_price > 0:
            current_gain_pct = (current_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct)
            max_loss_during_holding = min(max_loss_during_holding, current_gain_pct)
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price)
            
            # 计算保证盈利价格：卖出一半后，剩余持仓成本等于MA50*0.98
            # 公式：P_tomorrow = 2 * P_cost - MA50*0.98
            if current_ma50 > 0:
                profit_guarantee_price = 2 * current_buy_price - current_ma50 * 0.98
                # 确保保证盈利价格不低于成本价
                profit_guarantee_price = max(profit_guarantee_price, current_buy_price * 1.01)
        
        # 检查卖出条件
        should_sell = False
        sell_reason = ""
        sell_ratio = 100.0  # 默认全部卖出
        
        if current_position > 0:
            # 1. 检查是否触发保证盈利策略
            if not has_triggered_profit_guarantee and current_high_price >= profit_guarantee_price:
                should_sell = True
                sell_ratio = 50.0  # 卖出一半
                sell_reason = f"触发保证盈利策略，最高价 {current_high_price:.2f} 达到目标 {profit_guarantee_price:.2f}，卖出50%"
                has_triggered_profit_guarantee = True
                profit_guarantee_date = date  # 记录保证盈利触发日期
                
                # 记录保证盈利阶段
                current_trade_stages.append({
                    'stage': '保证盈利触发',
                    'date': date,
                    'price': current_price,
                    'ratio': 50.0,
                    'reason': sell_reason
                })
                
                # 记录保证盈利触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'profit_guarantee_trigger', 
                        [{'condition': '保证盈利触发', 'high_price': current_high_price, 'target_price': profit_guarantee_price}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 保证盈利触发: 最高价={current_high_price:.2f}, 目标价={profit_guarantee_price:.2f}")
                
            # 2. 检查止损条件（仅在未触发保证盈利策略时）
            elif not has_triggered_profit_guarantee and current_price < current_momentum_stop:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"止损触发，收盘价 {current_price:.2f} 低于动量止损 {current_momentum_stop:.2f}"
                
                # 记录止损阶段
                current_trade_stages.append({
                    'stage': '止损',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录止损触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'stop_loss_trigger', 
                        [{'condition': '止损触发', 'close_price': current_price, 'momentum_stop': current_momentum_stop}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 止损触发: 收盘价={current_price:.2f}, 止损价={current_momentum_stop:.2f}")
                
            # 3. 检查跟踪止盈条件（仅在已触发保证盈利策略后）
            elif has_triggered_profit_guarantee and current_price < current_ma50 * 0.98:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"跟踪止盈触发，收盘价 {current_price:.2f} 低于MA50*0.98 {current_ma50 * 0.98:.2f}"
                
                # 记录跟踪止盈阶段
                current_trade_stages.append({
                    'stage': '跟踪止盈',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录跟踪止盈触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'trailing_stop_trigger', 
                        [{'condition': '跟踪止盈触发', 'close_price': current_price, 'ma30_threshold': current_ma30 * 0.98}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跟踪止盈触发: 收盘价={current_price:.2f}, MA30*0.98={current_ma30 * 0.98:.2f}")
        
        # 执行卖出
        if should_sell and current_position > 0:
            # 计算实际卖出股数
            shares_to_sell = int(current_position * (sell_ratio / 100.0))
            if shares_to_sell <= 0:
                shares_to_sell = 1
            elif shares_to_sell > current_position:
                shares_to_sell = current_position
            
            # 执行卖出交易
            sell_price_with_slippage = current_price * (1 - slippage)
            sell_value_amount = shares_to_sell * sell_price_with_slippage
            commission = sell_value_amount * commission_rate
            stamp_duty = sell_value_amount * stamp_duty_rate
            cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
            
            # 更新持仓
            remaining_position = current_position - shares_to_sell
            positions[date] = remaining_position
            
            # 如果完全清仓，生成完整交易记录
            if remaining_position == 0:
                # 计算交易指标 - 使用实际交易天数
                total_holding_days = 0
                profit_guarantee_days = 0
                
                if current_buy_date:
                    # 计算清仓的实际交易天数
                    buy_idx = data.index.get_loc(current_buy_date)
                    sell_idx = data.index.get_loc(date)
                    total_holding_days = sell_idx - buy_idx + 1  # 包含买入当天
                    
                    # 计算保盈天数的实际交易天数
                    if profit_guarantee_date:
                        profit_idx = data.index.get_loc(profit_guarantee_date)
                        profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
                
                trade_return_pct = ((current_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
                
                # 计算交易回撤
                trade_drawdown_pct = 0.0
                if max_price_during_holding > 0:
                    trade_drawdown_pct = ((max_price_during_holding - current_price) / max_price_during_holding) * 100
                
                # 计算最大本金亏损幅度
                max_capital_loss_pct = 0
                if current_buy_price > 0 and min_price_during_holding != float('inf'):
                    max_capital_loss_pct = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
                
                # 构建交易说明
                stage_descriptions = []
                for stage in current_trade_stages:
                    stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
                
                full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else sell_reason
                
                # 记录完整交易
                trades.append({
                    '买入日期': current_buy_date,
                    '卖出日期': date,
                    '买入价格': current_buy_price,
                    '卖出价格': current_price,
                    '保盈天数': profit_guarantee_days,
                    '清仓天数': total_holding_days,
                    '交易收益率(%)': trade_return_pct,
                    '最大浮盈(%)': max_gain_during_holding * 100,
                    '交易回撤(%)': trade_drawdown_pct,
                    '最大本金亏损幅度(%)': max_capital_loss_pct,
                    '卖出原因': full_sell_reason,
                    '卖出比例(%)': 100.0,  # 最终都是100%卖出
                    '保证盈利价格': profit_guarantee_price
                })
                
                # print(f"完整交易记录: {current_buy_date} → {date}")  # 注释以提升性能
                # print(f"  买入价: {current_buy_price:.2f}, 卖出价: {current_price:.2f}")  # 注释以提升性能
                # print(f"  交易收益: {trade_return_pct:.2f}%, 最大浮盈: {max_gain_during_holding*100:.2f}%")  # 注释以提升性能
                # print(f"  交易过程: {full_sell_reason}")  # 注释以提升性能
                
                # 重置所有状态
                current_position = 0
                current_buy_price = 0
                current_buy_date = None
                has_triggered_profit_guarantee = False
                profit_guarantee_price = 0
                profit_guarantee_date = None
                max_gain_during_holding = 0
                max_loss_during_holding = 0
                max_price_during_holding = 0
                min_price_during_holding = float('inf')
                current_trade_stages = []
                
            else:
                # 部分卖出后，更新成本价（如果是保证盈利策略触发的卖出）
                if "保证盈利策略" in sell_reason:
                    # 根据策略设计，剩余持仓的成本应该等于MA50*0.98
                    current_buy_price = current_ma50 * 0.98
                    # print(f"保证盈利策略执行后，剩余持仓成本价调整为: {current_buy_price:.2f} (MA50*0.98)")  # 注释以提升性能
                
                current_position = remaining_position
            
            executed_sell_signals[date] = 1
            
            # print(f"卖出执行: {date}, 价格: {current_price:.2f}, 比例: {sell_ratio:.1f}%, 原因: {sell_reason}")  # 注释以提升性能
        
        # 执行买入（只在没有持仓且有买入信号时）
        elif current_position == 0 and buy_signals[date] == 1:
            buy_price_with_slippage = current_price * (1 + slippage)
            max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
            
            if max_shares > 0:
                buy_value_amount = max_shares * buy_price_with_slippage
                commission = buy_value_amount * commission_rate
                total_cost = buy_value_amount + commission
                
                if total_cost <= cash[prev_date]:
                    cash[date] = cash[prev_date] - total_cost
                    positions[date] = max_shares
                    current_position = max_shares
                    current_buy_price = current_price
                    current_buy_date = date
                    
                    # 重置状态变量
                    has_triggered_profit_guarantee = False
                    profit_guarantee_price = 0
                    profit_guarantee_date = None
                    max_gain_during_holding = 0
                    max_loss_during_holding = 0
                    max_price_during_holding = current_price
                    min_price_during_holding = current_price
                    current_trade_stages = []
                    
                    executed_buy_signals[date] = 1
                    
                    # print(f"买入执行: {date}, 价格: {current_price:.2f}, 数量: {max_shares}")  # 注释以提升性能
        
        # 更新持仓市值和组合价值
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    # 如果最后仍有持仓，按最后价格平仓
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        # 计算实际交易天数
        holding_days = 0
        if current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            final_idx = data.index.get_loc(final_date)
            holding_days = final_idx - buy_idx + 1  # 包含买入当天
        
        trade_return_pct = ((final_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
        
        # 确保最后一天的浮盈也被记录
        if current_buy_price > 0:
            final_gain_pct = (final_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, final_gain_pct)
            max_price_during_holding = max(max_price_during_holding, final_price)
            min_price_during_holding = min(min_price_during_holding, final_price)
        
        # 计算期末交易回撤和最大本金亏损
        trade_drawdown_pct = 0.0
        if max_price_during_holding > 0:
            trade_drawdown_pct = ((max_price_during_holding - final_price) / max_price_during_holding) * 100
        
        max_capital_loss_pct_final = 0
        if current_buy_price > 0 and min_price_during_holding != float('inf'):
            max_capital_loss_pct_final = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
        
        # 记录期末平仓阶段
        current_trade_stages.append({
            'stage': '期末平仓',
            'date': final_date,
            'price': final_price,
            'ratio': 100.0,
            'reason': '期末平仓'
        })
        
        # 构建完整交易说明
        stage_descriptions = []
        for stage in current_trade_stages:
            stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
        
        full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else '期末平仓'
        
        # 计算保盈天数的实际交易天数
        final_profit_guarantee_days = 0
        if profit_guarantee_date and current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            profit_idx = data.index.get_loc(profit_guarantee_date)
            final_profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
        
        trades.append({
            '买入日期': current_buy_date,
            '卖出日期': final_date,
            '买入价格': current_buy_price,
            '卖出价格': final_price,
            '保盈天数': final_profit_guarantee_days,
            '清仓天数': holding_days,
            '交易收益率(%)': trade_return_pct,
            '最大浮盈(%)': max_gain_during_holding * 100,
            '交易回撤(%)': trade_drawdown_pct,
            '最大本金亏损幅度(%)': max_capital_loss_pct_final,
            '卖出原因': full_sell_reason,
            '卖出比例(%)': 100.0,
            '保证盈利价格': profit_guarantee_price
        })
    
    # 计算统计指标
    total_days = (data.index[-1] - data.index[0]).days
    total_years = total_days / 365.0
    
    total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
    annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 else 0
    
    cumulative_max = portfolio_value.cummax()
    drawdown = (portfolio_value - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()
    
    daily_returns = portfolio_value.pct_change().fillna(0)
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() != 0 else 0
    
    # 交易统计
    num_trades = len(trades)
    win_count = sum(1 for trade in trades if trade['交易收益率(%)'] > 0)
    loss_count = num_trades - win_count
    
    win_rate = win_count / num_trades if num_trades > 0 else 0
    
    total_profit = sum(trade['交易收益率(%)'] for trade in trades if trade['交易收益率(%)'] > 0)
    total_loss = sum(abs(trade['交易收益率(%)']) for trade in trades if trade['交易收益率(%)'] < 0)
    
    avg_profit = total_profit / win_count if win_count > 0 else 0
    avg_loss = total_loss / loss_count if loss_count > 0 else 0
    profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
    
    # 创建结果
    results_df = pd.DataFrame({
        '收盘价': data['收盘'],
        '买入信号': executed_buy_signals,
        '卖出信号': executed_sell_signals,
        '持仓量': positions,
        '现金': cash,
        '组合价值': portfolio_value
    })
    
    stats_dict = {
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{profit_loss_ratio:.2f}",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}"
    }
    
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    return results_df, stats_dict, trade_log_df


def _run_backtest_with_ma30_strategy(stock_code, data, start_date, end_date,
                                    market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                    slippage, stamp_duty_rate, buy_logic="OR"):
    """
    保证盈利策略MA30版本，将所有MA50改为MA30
    
    策略逻辑：
    1. 33信号买入，记录成本价
    2. 每天计算保证盈利价格：第二天价格涨到多少时，卖出一半能让成本降到MA30*0.98
    3. 止损条件：收盘价低于动量止损（在未触发保证盈利前）
    4. 跟踪止盈：触发保证盈利后，收盘价低于MA30*0.98时清仓
    """
    import pandas as pd
    import numpy as np
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 确保必要指标存在
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        print(f"警告: 缺少必要指标 {missing_indicators}，无法执行MA30策略")
        return None, None, None
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 生成买入信号（包含总量和行业条件检查）
    buy_signals = _generate_signals_with_market_conditions(data, market_conditions, industry_conditions, buy_conditions, buy_logic, market_data, stock_industry, debugger)
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    executed_buy_signals = pd.Series(0, index=data.index)
    executed_sell_signals = pd.Series(0, index=data.index)
    
    # 交易记录
    trades = []
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    
    # 策略状态变量
    has_triggered_profit_guarantee = False  # 是否已触发保证盈利策略
    profit_guarantee_price = 0              # 保证盈利价格
    profit_guarantee_date = None            # 保证盈利触发日期
    max_gain_during_holding = 0.0           # 持仓期间最大浮盈
    max_loss_during_holding = 0.0           # 持仓期间最大浮亏
    max_price_during_holding = 0            # 持仓期间最高价
    min_price_during_holding = float('inf')  # 持仓期间最低价，初始化为无穷大
    
    # 新增：记录交易过程的变量
    current_trade_stages = []  # 记录当前交易的各个阶段
    
    # 回测主循环
    for i, date in enumerate(data.index):
        if i == 0:
            positions[date] = 0
            cash[date] = initial_capital
            holdings[date] = 0
            portfolio_value[date] = initial_capital
            continue
        
        prev_date = data.index[i-1]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        current_ma30 = data.loc[date, 'MA30']
        current_momentum_stop = data.loc[date, 'BREAKTHROUGH_MOMENTUM_STOP']
        
        # 默认继承前一天状态
        positions[date] = positions[prev_date]
        cash[date] = cash[prev_date]
        current_position = positions[prev_date]
        
        # 如果有持仓，更新浮盈浮亏和价格跟踪
        if current_position > 0 and current_buy_price > 0:
            current_gain_pct = (current_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct)
            max_loss_during_holding = min(max_loss_during_holding, current_gain_pct)
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price)
            
            # 计算保证盈利价格：卖出一半后，剩余持仓成本等于MA30*0.98
            # 公式：P_tomorrow = 2 * P_cost - MA30*0.98
            if current_ma30 > 0:
                profit_guarantee_price = 2 * current_buy_price - current_ma30 * 0.98
                # 确保保证盈利价格不低于成本价
                profit_guarantee_price = max(profit_guarantee_price, current_buy_price * 1.01)
        
        # 检查卖出条件
        should_sell = False
        sell_reason = ""
        sell_ratio = 100.0  # 默认全部卖出
        
        if current_position > 0:
            # 1. 检查是否触发保证盈利策略
            if not has_triggered_profit_guarantee and current_high_price >= profit_guarantee_price:
                should_sell = True
                sell_ratio = 50.0  # 卖出一半
                sell_reason = f"触发保证盈利策略，最高价 {current_high_price:.2f} 达到目标 {profit_guarantee_price:.2f}，卖出50%"
                has_triggered_profit_guarantee = True
                profit_guarantee_date = date  # 记录保证盈利触发日期
                
                # 记录保证盈利阶段
                current_trade_stages.append({
                    'stage': '保证盈利触发',
                    'date': date,
                    'price': current_price,
                    'ratio': 50.0,
                    'reason': sell_reason
                })
                
                # 记录保证盈利触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'profit_guarantee_trigger', 
                        [{'condition': '保证盈利触发', 'high_price': current_high_price, 'target_price': profit_guarantee_price}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 保证盈利触发: 最高价={current_high_price:.2f}, 目标价={profit_guarantee_price:.2f}")
                
            # 2. 检查止损条件（仅在未触发保证盈利策略时）
            elif not has_triggered_profit_guarantee and current_price < current_momentum_stop:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"止损触发，收盘价 {current_price:.2f} 低于动量止损 {current_momentum_stop:.2f}"
                
                # 记录止损阶段
                current_trade_stages.append({
                    'stage': '止损',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录止损触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'stop_loss_trigger', 
                        [{'condition': '止损触发', 'close_price': current_price, 'momentum_stop': current_momentum_stop}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 止损触发: 收盘价={current_price:.2f}, 止损价={current_momentum_stop:.2f}")
                
            # 3. 检查跟踪止盈条件（仅在已触发保证盈利策略后）
            elif has_triggered_profit_guarantee and current_price < current_ma30 * 0.98:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"跟踪止盈触发，收盘价 {current_price:.2f} 低于MA30*0.98 {current_ma30 * 0.98:.2f}"
                
                # 记录跟踪止盈阶段
                current_trade_stages.append({
                    'stage': '跟踪止盈',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录跟踪止盈触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'trailing_stop_trigger', 
                        [{'condition': '跟踪止盈触发', 'close_price': current_price, 'ma30_threshold': current_ma30 * 0.98}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跟踪止盈触发: 收盘价={current_price:.2f}, MA30*0.98={current_ma30 * 0.98:.2f}")
        
        # 执行卖出
        if should_sell and current_position > 0:
            # 计算实际卖出股数
            shares_to_sell = int(current_position * (sell_ratio / 100.0))
            if shares_to_sell <= 0:
                shares_to_sell = 1
            elif shares_to_sell > current_position:
                shares_to_sell = current_position
            
            # 执行卖出交易
            sell_price_with_slippage = current_price * (1 - slippage)
            sell_value_amount = shares_to_sell * sell_price_with_slippage
            commission = sell_value_amount * commission_rate
            stamp_duty = sell_value_amount * stamp_duty_rate
            cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
            
            # 更新持仓
            remaining_position = current_position - shares_to_sell
            positions[date] = remaining_position
            
            # 如果完全清仓，生成完整交易记录
            if remaining_position == 0:
                # 计算交易指标 - 使用实际交易天数
                total_holding_days = 0
                profit_guarantee_days = 0
                
                if current_buy_date:
                    # 计算清仓的实际交易天数
                    buy_idx = data.index.get_loc(current_buy_date)
                    sell_idx = data.index.get_loc(date)
                    total_holding_days = sell_idx - buy_idx + 1  # 包含买入当天
                    
                    # 计算保盈天数的实际交易天数
                    if profit_guarantee_date:
                        profit_idx = data.index.get_loc(profit_guarantee_date)
                        profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
                
                trade_return_pct = ((current_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
                
                # 计算交易回撤
                trade_drawdown_pct = 0.0
                if max_price_during_holding > 0:
                    trade_drawdown_pct = ((max_price_during_holding - current_price) / max_price_during_holding) * 100
                
                # 计算最大本金亏损幅度
                max_capital_loss_pct = 0
                if current_buy_price > 0 and min_price_during_holding != float('inf'):
                    max_capital_loss_pct = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
                
                # 构建交易说明
                stage_descriptions = []
                for stage in current_trade_stages:
                    stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
                
                full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else sell_reason
                
                # 记录完整交易
                trades.append({
                    '买入日期': current_buy_date,
                    '卖出日期': date,
                    '买入价格': current_buy_price,
                    '卖出价格': current_price,
                    '保盈天数': profit_guarantee_days,
                    '清仓天数': total_holding_days,
                    '交易收益率(%)': trade_return_pct,
                    '最大浮盈(%)': max_gain_during_holding * 100,
                    '交易回撤(%)': trade_drawdown_pct,
                    '最大本金亏损幅度(%)': max_capital_loss_pct,
                    '卖出原因': full_sell_reason,
                    '卖出比例(%)': 100.0,  # 最终都是100%卖出
                    '保证盈利价格': profit_guarantee_price
                })
                
                # 重置所有状态
                current_position = 0
                current_buy_price = 0
                current_buy_date = None
                has_triggered_profit_guarantee = False
                profit_guarantee_price = 0
                profit_guarantee_date = None
                max_gain_during_holding = 0
                max_loss_during_holding = 0
                max_price_during_holding = 0
                min_price_during_holding = float('inf')
                current_trade_stages = []
                
            else:
                # 部分卖出后，更新成本价（如果是保证盈利策略触发的卖出）
                if "保证盈利策略" in sell_reason:
                    # 根据策略设计，剩余持仓的成本应该等于MA30*0.98
                    current_buy_price = current_ma30 * 0.98
                
                current_position = remaining_position
            
            executed_sell_signals[date] = 1
        
        # 执行买入（只在没有持仓且有买入信号时）
        elif current_position == 0 and buy_signals[date] == 1:
            buy_price_with_slippage = current_price * (1 + slippage)
            max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
            
            if max_shares > 0:
                buy_value_amount = max_shares * buy_price_with_slippage
                commission = buy_value_amount * commission_rate
                total_cost = buy_value_amount + commission
                
                if total_cost <= cash[prev_date]:
                    cash[date] = cash[prev_date] - total_cost
                    positions[date] = max_shares
                    current_position = max_shares
                    current_buy_price = current_price
                    current_buy_date = date
                    
                    # 重置状态变量
                    has_triggered_profit_guarantee = False
                    profit_guarantee_price = 0
                    profit_guarantee_date = None
                    max_gain_during_holding = 0
                    max_loss_during_holding = 0
                    max_price_during_holding = current_price
                    min_price_during_holding = current_price
                    current_trade_stages = []
                    
                    executed_buy_signals[date] = 1
        
        # 更新持仓市值和组合价值
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    # 如果最后仍有持仓，按最后价格平仓
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        # 计算实际交易天数
        holding_days = 0
        if current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            final_idx = data.index.get_loc(final_date)
            holding_days = final_idx - buy_idx + 1  # 包含买入当天
        
        trade_return_pct = ((final_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
        
        # 确保最后一天的浮盈也被记录
        if current_buy_price > 0:
            final_gain_pct = (final_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, final_gain_pct)
            max_price_during_holding = max(max_price_during_holding, final_price)
            min_price_during_holding = min(min_price_during_holding, final_price)
        
        # 计算期末交易回撤和最大本金亏损
        trade_drawdown_pct = 0.0
        if max_price_during_holding > 0:
            trade_drawdown_pct = ((max_price_during_holding - final_price) / max_price_during_holding) * 100
        
        max_capital_loss_pct_final = 0
        if current_buy_price > 0 and min_price_during_holding != float('inf'):
            max_capital_loss_pct_final = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
        
        # 记录期末平仓阶段
        current_trade_stages.append({
            'stage': '期末平仓',
            'date': final_date,
            'price': final_price,
            'ratio': 100.0,
            'reason': '期末平仓'
        })
        
        # 构建完整交易说明
        stage_descriptions = []
        for stage in current_trade_stages:
            stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
        
        full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else '期末平仓'
        
        # 计算保盈天数的实际交易天数
        final_profit_guarantee_days = 0
        if profit_guarantee_date and current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            profit_idx = data.index.get_loc(profit_guarantee_date)
            final_profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
        
        trades.append({
            '买入日期': current_buy_date,
            '卖出日期': final_date,
            '买入价格': current_buy_price,
            '卖出价格': final_price,
            '保盈天数': final_profit_guarantee_days,
            '清仓天数': holding_days,
            '交易收益率(%)': trade_return_pct,
            '最大浮盈(%)': max_gain_during_holding * 100,
            '交易回撤(%)': trade_drawdown_pct,
            '最大本金亏损幅度(%)': max_capital_loss_pct_final,
            '卖出原因': full_sell_reason,
            '卖出比例(%)': 100.0,
            '保证盈利价格': profit_guarantee_price
        })
    
    # 计算统计指标
    total_days = (data.index[-1] - data.index[0]).days
    total_years = total_days / 365.0
    
    total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
    annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 else 0
    
    cumulative_max = portfolio_value.cummax()
    drawdown = (portfolio_value - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()
    
    daily_returns = portfolio_value.pct_change().fillna(0)
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() != 0 else 0
    
    # 交易统计
    num_trades = len(trades)
    win_count = sum(1 for trade in trades if trade['交易收益率(%)'] > 0)
    loss_count = num_trades - win_count
    
    win_rate = win_count / num_trades if num_trades > 0 else 0
    
    total_profit = sum(trade['交易收益率(%)'] for trade in trades if trade['交易收益率(%)'] > 0)
    total_loss = sum(abs(trade['交易收益率(%)']) for trade in trades if trade['交易收益率(%)'] < 0)
    
    avg_profit = total_profit / win_count if win_count > 0 else 0
    avg_loss = total_loss / loss_count if loss_count > 0 else 0
    profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
    
    # 创建结果
    results_df = pd.DataFrame({
        '收盘价': data['收盘'],
        '买入信号': executed_buy_signals,
        '卖出信号': executed_sell_signals,
        '持仓量': positions,
        '现金': cash,
        '组合价值': portfolio_value
    })
    
    stats_dict = {
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{profit_loss_ratio:.2f}",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}"
    }
    
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    return results_df, stats_dict, trade_log_df


def _run_backtest_with_startup_ma30_strategy(stock_code, data, start_date, end_date,
                                           market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                           slippage, stamp_duty_rate, buy_logic="OR", debugger=None):
    """
    启动突破+MA30策略版本，使用启动突破信号作为买入触发条件
    
    策略逻辑：
    1. 启动突破信号买入，记录成本价
    2. 每天计算保证盈利价格：第二天价格涨到多少时，卖出一半能让成本降到MA30*0.98
    3. 止损条件：收盘价低于动量止损（在未触发保证盈利前）
    4. 跟踪止盈：触发保证盈利后，收盘价低于MA30*0.98时清仓
    """
    import pandas as pd
    import numpy as np
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 确保必要指标存在（包括启动突破信号）
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP', '启动突破信号']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        print(f"警告: 缺少必要指标 {missing_indicators}，无法执行启动突破+MA30策略")
        return None, None, None
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 生成启动突破信号的买入信号（忽略传入的buy_conditions，直接使用启动突破信号）
    startup_buy_conditions = [{'indicator1': '启动突破信号', 'condition': '等于', 'value': 1, 'use_value': True}]
    buy_signals = _generate_signals_with_market_conditions(data, market_conditions, industry_conditions, startup_buy_conditions, buy_logic, market_data, stock_industry, debugger)
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    executed_buy_signals = pd.Series(0, index=data.index)
    executed_sell_signals = pd.Series(0, index=data.index)
    
    # 交易记录
    trades = []
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    
    # 策略状态变量
    has_triggered_profit_guarantee = False  # 是否已触发保证盈利策略
    profit_guarantee_price = 0              # 保证盈利价格
    profit_guarantee_date = None            # 保证盈利触发日期
    max_gain_during_holding = 0.0           # 持仓期间最大浮盈
    max_loss_during_holding = 0.0           # 持仓期间最大浮亏
    max_price_during_holding = 0            # 持仓期间最高价
    min_price_during_holding = float('inf')  # 持仓期间最低价，初始化为无穷大
    
    # 新增：记录交易过程的变量
    current_trade_stages = []  # 记录当前交易的各个阶段
    
    # 回测主循环
    for i, date in enumerate(data.index):
        if i == 0:
            positions[date] = 0
            cash[date] = initial_capital
            holdings[date] = 0
            portfolio_value[date] = initial_capital
            continue
        
        prev_date = data.index[i-1]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        current_ma30 = data.loc[date, 'MA30']
        current_momentum_stop = data.loc[date, 'BREAKTHROUGH_MOMENTUM_STOP']
        
        # 默认继承前一天状态
        positions[date] = positions[prev_date]
        cash[date] = cash[prev_date]
        current_position = positions[prev_date]
        
        # 如果有持仓，更新浮盈浮亏和价格跟踪
        if current_position > 0 and current_buy_price > 0:
            current_gain_pct = (current_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct)
            max_loss_during_holding = min(max_loss_during_holding, current_gain_pct)
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price)
            
            # 计算保证盈利价格：卖出一半后，剩余持仓成本等于MA30*0.98
            # 公式：P_tomorrow = 2 * P_cost - MA30*0.98
            if current_ma30 > 0:
                profit_guarantee_price = 2 * current_buy_price - current_ma30 * 0.98
                # 确保保证盈利价格不低于成本价
                profit_guarantee_price = max(profit_guarantee_price, current_buy_price * 1.01)
        
        # 检查卖出条件
        should_sell = False
        sell_reason = ""
        sell_ratio = 100.0  # 默认全部卖出
        
        if current_position > 0:
            # 1. 检查是否触发保证盈利策略
            if not has_triggered_profit_guarantee and current_high_price >= profit_guarantee_price:
                should_sell = True
                sell_ratio = 50.0  # 卖出一半
                sell_reason = f"触发保证盈利策略，最高价 {current_high_price:.2f} 达到目标 {profit_guarantee_price:.2f}，卖出50%"
                has_triggered_profit_guarantee = True
                profit_guarantee_date = date  # 记录保证盈利触发日期
                
                # 记录保证盈利阶段
                current_trade_stages.append({
                    'stage': '保证盈利触发',
                    'date': date,
                    'price': current_price,
                    'ratio': 50.0,
                    'reason': sell_reason
                })
                
                # 记录保证盈利触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'profit_guarantee_trigger', 
                        [{'condition': '保证盈利触发', 'high_price': current_high_price, 'target_price': profit_guarantee_price}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 保证盈利触发: 最高价={current_high_price:.2f}, 目标价={profit_guarantee_price:.2f}")
                
            # 2. 检查止损条件（仅在未触发保证盈利策略时）
            elif not has_triggered_profit_guarantee and current_price < current_momentum_stop:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"止损触发，收盘价 {current_price:.2f} 低于动量止损 {current_momentum_stop:.2f}"
                
                # 记录止损阶段
                current_trade_stages.append({
                    'stage': '止损',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录止损触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'stop_loss_trigger', 
                        [{'condition': '止损触发', 'close_price': current_price, 'momentum_stop': current_momentum_stop}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 止损触发: 收盘价={current_price:.2f}, 止损价={current_momentum_stop:.2f}")
                
            # 3. 检查跟踪止盈条件（仅在已触发保证盈利策略后）
            elif has_triggered_profit_guarantee and current_price < current_ma30 * 0.98:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"跟踪止盈触发，收盘价 {current_price:.2f} 低于MA30*0.98 {current_ma30 * 0.98:.2f}"
                
                # 记录跟踪止盈阶段
                current_trade_stages.append({
                    'stage': '跟踪止盈',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录跟踪止盈触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'trailing_stop_trigger', 
                        [{'condition': '跟踪止盈触发', 'close_price': current_price, 'ma30_threshold': current_ma30 * 0.98}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跟踪止盈触发: 收盘价={current_price:.2f}, MA30*0.98={current_ma30 * 0.98:.2f}")
        
        # 执行卖出
        if should_sell and current_position > 0:
            # 计算实际卖出股数
            shares_to_sell = int(current_position * (sell_ratio / 100.0))
            if shares_to_sell <= 0:
                shares_to_sell = 1
            elif shares_to_sell > current_position:
                shares_to_sell = current_position
            
            # 执行卖出交易
            sell_price_with_slippage = current_price * (1 - slippage)
            sell_value_amount = shares_to_sell * sell_price_with_slippage
            commission = sell_value_amount * commission_rate
            stamp_duty = sell_value_amount * stamp_duty_rate
            cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
            
            # 更新持仓
            remaining_position = current_position - shares_to_sell
            positions[date] = remaining_position
            
            # 如果完全清仓，生成完整交易记录
            if remaining_position == 0:
                # 计算交易指标 - 使用实际交易天数
                total_holding_days = 0
                profit_guarantee_days = 0
                
                if current_buy_date:
                    # 计算清仓的实际交易天数
                    buy_idx = data.index.get_loc(current_buy_date)
                    sell_idx = data.index.get_loc(date)
                    total_holding_days = sell_idx - buy_idx + 1  # 包含买入当天
                    
                    # 计算保盈天数的实际交易天数
                    if profit_guarantee_date:
                        profit_idx = data.index.get_loc(profit_guarantee_date)
                        profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
                
                trade_return_pct = ((current_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
                
                # 计算交易回撤
                trade_drawdown_pct = 0.0
                if max_price_during_holding > 0:
                    trade_drawdown_pct = ((max_price_during_holding - current_price) / max_price_during_holding) * 100
                
                # 计算最大本金亏损幅度
                max_capital_loss_pct = 0
                if current_buy_price > 0 and min_price_during_holding != float('inf'):
                    max_capital_loss_pct = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
                
                # 构建交易说明
                stage_descriptions = []
                for stage in current_trade_stages:
                    stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
                
                full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else sell_reason
                
                # 记录完整交易
                trades.append({
                    '买入日期': current_buy_date,
                    '卖出日期': date,
                    '买入价格': current_buy_price,
                    '卖出价格': current_price,
                    '保盈天数': profit_guarantee_days,
                    '清仓天数': total_holding_days,
                    '交易收益率(%)': trade_return_pct,
                    '最大浮盈(%)': max_gain_during_holding * 100,
                    '交易回撤(%)': trade_drawdown_pct,
                    '最大本金亏损幅度(%)': max_capital_loss_pct,
                    '卖出原因': full_sell_reason,
                    '卖出比例(%)': 100.0,  # 最终都是100%卖出
                    '保证盈利价格': profit_guarantee_price
                })
                
                # 重置所有状态
                current_position = 0
                current_buy_price = 0
                current_buy_date = None
                has_triggered_profit_guarantee = False
                profit_guarantee_price = 0
                profit_guarantee_date = None
                max_gain_during_holding = 0
                max_loss_during_holding = 0
                max_price_during_holding = 0
                min_price_during_holding = float('inf')
                current_trade_stages = []
                
            else:
                # 部分卖出后，更新成本价（如果是保证盈利策略触发的卖出）
                if "保证盈利策略" in sell_reason:
                    # 根据策略设计，剩余持仓的成本应该等于MA30*0.98
                    current_buy_price = current_ma30 * 0.98
                
                current_position = remaining_position
            
            executed_sell_signals[date] = 1
        
        # 执行买入（只在没有持仓且有买入信号时）
        elif current_position == 0 and buy_signals[date] == 1:
            buy_price_with_slippage = current_price * (1 + slippage)
            max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
            
            if max_shares > 0:
                buy_value_amount = max_shares * buy_price_with_slippage
                commission = buy_value_amount * commission_rate
                total_cost = buy_value_amount + commission
                
                if total_cost <= cash[prev_date]:
                    cash[date] = cash[prev_date] - total_cost
                    positions[date] = max_shares
                    current_position = max_shares
                    current_buy_price = current_price
                    current_buy_date = date
                    
                    # 重置状态变量
                    has_triggered_profit_guarantee = False
                    profit_guarantee_price = 0
                    profit_guarantee_date = None
                    max_gain_during_holding = 0
                    max_loss_during_holding = 0
                    max_price_during_holding = current_price
                    min_price_during_holding = current_price
                    current_trade_stages = []
                    
                    executed_buy_signals[date] = 1
        
        # 更新持仓市值和组合价值
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    # 如果最后仍有持仓，按最后价格平仓
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        # 计算实际交易天数
        holding_days = 0
        if current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            final_idx = data.index.get_loc(final_date)
            holding_days = final_idx - buy_idx + 1  # 包含买入当天
        
        trade_return_pct = ((final_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
        
        # 确保最后一天的浮盈也被记录
        if current_buy_price > 0:
            final_gain_pct = (final_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, final_gain_pct)
            max_price_during_holding = max(max_price_during_holding, final_price)
            min_price_during_holding = min(min_price_during_holding, final_price)
        
        # 计算期末交易回撤和最大本金亏损
        trade_drawdown_pct = 0.0
        if max_price_during_holding > 0:
            trade_drawdown_pct = ((max_price_during_holding - final_price) / max_price_during_holding) * 100
        
        max_capital_loss_pct_final = 0
        if current_buy_price > 0 and min_price_during_holding != float('inf'):
            max_capital_loss_pct_final = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
        
        # 记录期末平仓阶段
        current_trade_stages.append({
            'stage': '期末平仓',
            'date': final_date,
            'price': final_price,
            'ratio': 100.0,
            'reason': '期末平仓'
        })
        
        # 构建完整交易说明
        stage_descriptions = []
        for stage in current_trade_stages:
            stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
        
        full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else '期末平仓'
        
        # 计算保盈天数的实际交易天数
        final_profit_guarantee_days = 0
        if profit_guarantee_date and current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            profit_idx = data.index.get_loc(profit_guarantee_date)
            final_profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
        
        trades.append({
            '买入日期': current_buy_date,
            '卖出日期': final_date,
            '买入价格': current_buy_price,
            '卖出价格': final_price,
            '保盈天数': final_profit_guarantee_days,
            '清仓天数': holding_days,
            '交易收益率(%)': trade_return_pct,
            '最大浮盈(%)': max_gain_during_holding * 100,
            '交易回撤(%)': trade_drawdown_pct,
            '最大本金亏损幅度(%)': max_capital_loss_pct_final,
            '卖出原因': full_sell_reason,
            '卖出比例(%)': 100.0,
            '保证盈利价格': profit_guarantee_price
        })
    
    # 计算统计指标
    total_days = (data.index[-1] - data.index[0]).days
    total_years = total_days / 365.0
    
    total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
    annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 else 0
    
    cumulative_max = portfolio_value.cummax()
    drawdown = (portfolio_value - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()
    
    daily_returns = portfolio_value.pct_change().fillna(0)
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() != 0 else 0
    
    # 交易统计
    num_trades = len(trades)
    win_count = sum(1 for trade in trades if trade['交易收益率(%)'] > 0)
    loss_count = num_trades - win_count
    
    win_rate = win_count / num_trades if num_trades > 0 else 0
    
    total_profit = sum(trade['交易收益率(%)'] for trade in trades if trade['交易收益率(%)'] > 0)
    total_loss = sum(abs(trade['交易收益率(%)']) for trade in trades if trade['交易收益率(%)'] < 0)
    
    avg_profit = total_profit / win_count if win_count > 0 else 0
    avg_loss = total_loss / loss_count if loss_count > 0 else 0
    profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
    
    # 创建结果
    results_df = pd.DataFrame({
        '收盘价': data['收盘'],
        '买入信号': executed_buy_signals,
        '卖出信号': executed_sell_signals,
        '持仓量': positions,
        '现金': cash,
        '组合价值': portfolio_value
    })
    
    stats_dict = {
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{profit_loss_ratio:.2f}",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}"
    }
    
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    return results_df, stats_dict, trade_log_df



def _run_backtest_with_third_high_previous_peak_strategy(stock_code, data, start_date, end_date,
                                                       market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                                       slippage, stamp_duty_rate, buy_logic="OR", debugger=None):
    """
    第三次创新高-前高买入策略（原版），基于第三次创新高策略改进
    
    策略逻辑：
    1. 首次突破信号：记录突破高点但不买入
    2. 二次突破信号：记录突破高点但不买入
    3. 第三次创新高：以前两次突破高点的最高值买入（而非当天收盘价）
    4. 等待期间跌破动量止损则重置计数
    5. 每天计算保证盈利价格：第二天价格涨到多少时，卖出一半能让成本降到MA30*0.98
    6. 止损条件：收盘价低于动量止损（在未触发保证盈利前）
    7. 跟踪止盈：触发保证盈利后，收盘价低于MA30*0.98时清仓
    """
    import pandas as pd
    import numpy as np
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 确保必要指标存在
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP', '首次突破信号', '二次突破信号']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        print(f"警告: 缺少必要指标 {missing_indicators}，无法执行第三次创新高-前高买入策略")
        return None, None, None
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 初始化买入信号序列（不直接使用启动突破信号，手动处理）
    buy_signals = pd.Series(0, index=data.index)
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    executed_buy_signals = pd.Series(0, index=data.index)
    executed_sell_signals = pd.Series(0, index=data.index)
    
    # 交易记录
    trades = []
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    
    # 策略状态变量
    has_triggered_profit_guarantee = False  # 是否已触发保证盈利策略
    profit_guarantee_price = 0              # 保证盈利价格
    profit_guarantee_date = None            # 保证盈利触发日期
    max_gain_during_holding = 0.0           # 持仓期间最大浮盈
    max_loss_during_holding = 0.0           # 持仓期间最大浮亏
    max_price_during_holding = 0            # 持仓期间最高价
    min_price_during_holding = float('inf')  # 持仓期间最低价，初始化为无穷大
    
    # 第三次创新高策略专用状态变量（新策略增强版）
    breakthrough_count = 0                  # 突破次数计数器
    highest_price_record = 0                # 记录的总最高价（用于判断第三次创新高）
    first_breakthrough_high = 0             # 首次突破的高点
    second_breakthrough_high = 0            # 二次突破的高点
    waiting_for_third = False               # 是否在等待第三次创新高
    
    # 新增：记录交易过程的变量
    current_trade_stages = []  # 记录当前交易的各个阶段
    
    # 回测主循环
    for i, date in enumerate(data.index):
        if i == 0:
            positions[date] = 0
            cash[date] = initial_capital
            holdings[date] = 0
            portfolio_value[date] = initial_capital
            continue
        
        prev_date = data.index[i-1]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        current_open_price = data.loc[date, '开盘'] if '开盘' in data.columns else data.loc[date, '开盘价'] if '开盘价' in data.columns else current_price
        current_ma30 = data.loc[date, 'MA30']
        current_momentum_stop = data.loc[date, 'BREAKTHROUGH_MOMENTUM_STOP']
        
        # 记录第三次创新高策略每日状态
        if debugger and debugger.enable_debug:
            stock_data = data.loc[date].to_dict()
            stock_data['动量止损'] = current_momentum_stop
            stock_data['MA30'] = current_ma30
            
            # 构建状态描述
            status_info = []
            status_info.append(f"收盘:{current_price:.2f}")
            status_info.append(f"最高:{current_high_price:.2f}")
            status_info.append(f"开盘:{current_open_price:.2f}")
            status_info.append(f"动量止损:{current_momentum_stop:.2f}")
            status_info.append(f"MA30:{current_ma30:.2f}")
            
            if breakthrough_count > 0:
                status_info.append(f"首次高点:{first_breakthrough_high:.2f}")
            if breakthrough_count > 1:
                status_info.append(f"二次高点:{second_breakthrough_high:.2f}")
                status_info.append(f"历史最高:{highest_price_record:.2f}")
            
            operation = ""
            reason = " | ".join(status_info)
            if positions[prev_date] > 0:
                profit_pct = ((current_price / current_buy_price) - 1) * 100
                reason += f" | 买入成本:{current_buy_price:.2f} | 持仓盈亏:{profit_pct:.2f}%"
            
            debugger.record_third_high_status(
                date.strftime('%Y-%m-%d'), 
                stock_data,
                breakthrough_count,
                first_breakthrough_high,
                second_breakthrough_high,
                waiting_for_third,
                positions[prev_date],
                operation,
                reason
            )
        
        # 默认继承前一天状态
        positions[date] = positions[prev_date]
        cash[date] = cash[prev_date]
        current_position = positions[prev_date]
        
        # 如果有持仓，更新浮盈浮亏和价格跟踪
        if current_position > 0 and current_buy_price > 0:
            current_gain_pct = (current_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct)
            max_loss_during_holding = min(max_loss_during_holding, current_gain_pct)
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price)
            
            # 计算保证盈利价格：卖出一半后，剩余持仓成本等于MA30*0.98
            # 公式：P_tomorrow = 2 * P_cost - MA30*0.98
            if current_ma30 > 0:
                profit_guarantee_price = 2 * current_buy_price - current_ma30 * 0.98
                # 确保保证盈利价格不低于成本价
                profit_guarantee_price = max(profit_guarantee_price, current_buy_price * 1.01)
        
        # 检查卖出条件
        should_sell = False
        sell_reason = ""
        sell_ratio = 100.0  # 默认全部卖出
        
        if current_position > 0:
            # 1. 检查是否触发保证盈利策略
            if not has_triggered_profit_guarantee and current_high_price >= profit_guarantee_price:
                should_sell = True
                sell_ratio = 50.0  # 卖出一半
                sell_reason = f"触发保证盈利策略，最高价 {current_high_price:.2f} 达到目标 {profit_guarantee_price:.2f}，卖出50%"
                has_triggered_profit_guarantee = True
                profit_guarantee_date = date  # 记录保证盈利触发日期
                
                # 记录保证盈利阶段
                current_trade_stages.append({
                    'stage': '保证盈利触发',
                    'date': date,
                    'price': current_price,
                    'ratio': 50.0,
                    'reason': sell_reason
                })
                
                # 记录保证盈利触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'profit_guarantee_trigger', 
                        [{'condition': '保证盈利触发', 'high_price': current_high_price, 'target_price': profit_guarantee_price}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 保证盈利触发: 最高价={current_high_price:.2f}, 目标价={profit_guarantee_price:.2f}")
                
            # 2. 检查止损条件（仅在未触发保证盈利策略时）
            elif not has_triggered_profit_guarantee and current_price < current_momentum_stop:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"止损触发，收盘价 {current_price:.2f} 低于动量止损 {current_momentum_stop:.2f}"
                
                # 记录止损阶段
                current_trade_stages.append({
                    'stage': '止损',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录止损触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'stop_loss_trigger', 
                        [{'condition': '止损触发', 'close_price': current_price, 'momentum_stop': current_momentum_stop}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 止损触发: 收盘价={current_price:.2f}, 止损价={current_momentum_stop:.2f}")
                
            # 3. 检查跟踪止盈条件（仅在已触发保证盈利策略后）
            elif has_triggered_profit_guarantee and current_price < current_ma30 * 0.98:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"跟踪止盈触发，收盘价 {current_price:.2f} 低于MA30*0.98 {current_ma30 * 0.98:.2f}"
                
                # 记录跟踪止盈阶段
                current_trade_stages.append({
                    'stage': '跟踪止盈',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录跟踪止盈触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'trailing_stop_trigger', 
                        [{'condition': '跟踪止盈触发', 'close_price': current_price, 'ma30_threshold': current_ma30 * 0.98}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跟踪止盈触发: 收盘价={current_price:.2f}, MA30*0.98={current_ma30 * 0.98:.2f}")
        
        # 执行卖出
        if should_sell and current_position > 0:
            # 计算实际卖出股数
            shares_to_sell = int(current_position * (sell_ratio / 100.0))
            if shares_to_sell <= 0:
                shares_to_sell = 1
            elif shares_to_sell > current_position:
                shares_to_sell = current_position
            
            # 执行卖出交易
            sell_price_with_slippage = current_price * (1 - slippage)
            sell_value_amount = shares_to_sell * sell_price_with_slippage
            commission = sell_value_amount * commission_rate
            stamp_duty = sell_value_amount * stamp_duty_rate
            cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
            
            # 更新持仓
            remaining_position = current_position - shares_to_sell
            positions[date] = remaining_position
            
            # 如果完全清仓，生成完整交易记录
            if remaining_position == 0:
                # 计算交易指标 - 使用实际交易天数
                total_holding_days = 0
                profit_guarantee_days = 0
                
                if current_buy_date:
                    # 计算清仓的实际交易天数
                    buy_idx = data.index.get_loc(current_buy_date)
                    sell_idx = data.index.get_loc(date)
                    total_holding_days = sell_idx - buy_idx + 1  # 包含买入当天
                    
                    # 计算保盈天数的实际交易天数
                    if profit_guarantee_date:
                        profit_idx = data.index.get_loc(profit_guarantee_date)
                        profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
                
                trade_return_pct = ((current_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
                
                # 计算交易回撤
                trade_drawdown_pct = 0.0
                if max_price_during_holding > 0:
                    trade_drawdown_pct = ((max_price_during_holding - current_price) / max_price_during_holding) * 100
                
                # 计算最大本金亏损幅度
                max_capital_loss_pct = 0
                if current_buy_price > 0 and min_price_during_holding != float('inf'):
                    max_capital_loss_pct = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
                
                # 构建交易说明
                stage_descriptions = []
                for stage in current_trade_stages:
                    stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
                
                full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else sell_reason
                
                # 记录完整交易
                trades.append({
                    '买入日期': current_buy_date,
                    '卖出日期': date,
                    '买入价格': current_buy_price,
                    '卖出价格': current_price,
                    '保盈天数': profit_guarantee_days,
                    '清仓天数': total_holding_days,
                    '交易收益率(%)': trade_return_pct,
                    '最大浮盈(%)': max_gain_during_holding * 100,
                    '交易回撤(%)': trade_drawdown_pct,
                    '最大本金亏损幅度(%)': max_capital_loss_pct,
                    '卖出原因': full_sell_reason,
                    '卖出比例(%)': 100.0,  # 最终都是100%卖出
                    '保证盈利价格': profit_guarantee_price
                })
                
                # 重置所有状态
                current_position = 0
                current_buy_price = 0
                current_buy_date = None
                has_triggered_profit_guarantee = False
                profit_guarantee_price = 0
                profit_guarantee_date = None
                max_gain_during_holding = 0
                max_loss_during_holding = 0
                max_price_during_holding = 0
                min_price_during_holding = float('inf')
                current_trade_stages = []
                # 清仓时重置突破状态
                breakthrough_count = 0
                waiting_for_third = False
                highest_price_record = 0
                first_breakthrough_high = 0
                second_breakthrough_high = 0
                
            else:
                # 部分卖出后，更新成本价（如果是保证盈利策略触发的卖出）
                if "保证盈利策略" in sell_reason:
                    # 根据策略设计，剩余持仓的成本应该等于MA30*0.98
                    current_buy_price = current_ma30 * 0.98
                
                current_position = remaining_position
            
            executed_sell_signals[date] = 1
        
        # 第三次创新高-前高买入逻辑（核心修改）
        elif current_position == 0:
            # 检查市场和行业条件是否满足
            market_ok = True
            industry_ok = True
            
            # 如果有市场条件限制，则检查
            if market_conditions:
                market_ok = _check_market_conditions(market_data, date, market_conditions)
            
            # 如果有行业条件限制，则检查  
            if industry_conditions and stock_industry:
                industry_ok = _check_industry_conditions(market_data, date, stock_industry, industry_conditions)
            
            if not market_ok or not industry_ok:
                continue
            
            # 首次突破检测
            if data.loc[date, '首次突破信号'] == 1 and breakthrough_count == 0:
                breakthrough_count = 1
                first_breakthrough_high = data.loc[date, '最高']  # 记录首次突破高点
                highest_price_record = first_breakthrough_high   # 更新总最高价记录
                waiting_for_third = True
                
                # 记录首次突破调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'breakthrough_first', 
                        [{'condition': '首次突破信号', 'value': 1}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 首次突破检测: 突破高点={first_breakthrough_high:.2f}")
                
                # 继承前一天的资产状态（修复资产跳变问题）
                cash[date] = cash[prev_date]
                positions[date] = positions[prev_date]
            
            # 二次突破检测
            elif data.loc[date, '二次突破信号'] == 1 and breakthrough_count == 1:
                breakthrough_count = 2
                second_breakthrough_high = data.loc[date, '最高']  # 记录二次突破高点
                highest_price_record = max(highest_price_record, second_breakthrough_high)  # 更新总最高价记录
                
                # 记录二次突破调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'breakthrough_second', 
                        [{'condition': '二次突破信号', 'value': 1}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 二次突破检测: 突破高点={second_breakthrough_high:.2f}")
                
                # 继承前一天的资产状态（修复资产跳变问题）
                cash[date] = cash[prev_date]
                positions[date] = positions[prev_date]
            
            # 检查动量止损重置条件（适用于所有等待状态 - 修复BUG）
            if breakthrough_count > 0 and waiting_for_third and positions[prev_date] == 0:
                if data.loc[date, '收盘'] < current_momentum_stop:
                    # 跌破止损，重置计数
                    old_breakthrough_count = breakthrough_count
                    breakthrough_count = 0
                    waiting_for_third = False
                    highest_price_record = 0
                    first_breakthrough_high = 0
                    second_breakthrough_high = 0
                    
                    # 记录重置调试信息
                    if debugger and debugger.enable_debug:
                        stock_data = data.loc[date].to_dict()
                        debugger.record_signal_check(
                            date.strftime('%Y-%m-%d'), 'breakthrough_reset', 
                            [{'condition': '跌破动量止损', 'close_price': current_price, 'momentum_stop': current_momentum_stop, 'breakthrough_count_before': old_breakthrough_count}],
                            [True], 0, stock_data
                        )
                        print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跌破止损重置: 收盘={current_price:.2f}, 止损={current_momentum_stop:.2f}, 重置前突破计数={old_breakthrough_count}")
                    
                    # 在continue前执行资产计算（修复资产跳变问题）
                    holdings[date] = positions[date] * current_price
                    portfolio_value[date] = cash[date] + holdings[date]
                    continue
            
            # 等待第三次创新高（只有在没有被重置的情况下才检查）
            if breakthrough_count == 2 and waiting_for_third:
                # 检查是否创新高（必须超过之前记录的最高价）
                if data.loc[date, '最高'] > highest_price_record:
                    # 第三次创新高，执行买入
                    # 核心修改：使用前两次突破高点的最高值作为买入价格，但如果开盘价更高则用开盘价
                    target_buy_price = max(first_breakthrough_high, second_breakthrough_high)
                    
                    # 如果开盘价高于目标买入价格，说明跳空高开，使用开盘价买入
                    if current_open_price > target_buy_price:
                        buy_price = current_open_price
                    else:
                        buy_price = target_buy_price
                    
                    buy_price_with_slippage = buy_price * (1 + slippage)
                    max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
                    
                    if max_shares > 0:
                        buy_value_amount = max_shares * buy_price_with_slippage
                        commission = buy_value_amount * commission_rate
                        total_cost = buy_value_amount + commission
                        
                        if total_cost <= cash[prev_date]:
                            cash[date] = cash[prev_date] - total_cost
                            positions[date] = max_shares
                            current_position = max_shares
                            current_buy_price = buy_price  # 使用前两次突破高点作为成本价
                            current_buy_date = date
                            
                            # 重置状态变量
                            has_triggered_profit_guarantee = False
                            profit_guarantee_price = 0
                            profit_guarantee_date = None
                            max_gain_during_holding = 0
                            max_loss_during_holding = 0
                            max_price_during_holding = current_price
                            min_price_during_holding = current_price
                            current_trade_stages = []
                            
                            # 不在买入时重置突破计数，保持为2，与strategy_signals.py保持一致
                            
                            executed_buy_signals[date] = 1
                            
                            # 记录第三次创新高买入调试信息
                            if debugger and debugger.enable_debug:
                                stock_data = data.loc[date].to_dict()
                                debugger.record_third_high_buy_signal(
                                    date.strftime('%Y-%m-%d'),
                                    stock_data,
                                    data.loc[date, '最高'],
                                    target_buy_price,
                                    buy_price,
                                    max_shares
                                )
        
        # 更新持仓市值和组合价值
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    # 如果最后仍有持仓，按最后价格平仓
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        # 计算实际交易天数
        holding_days = 0
        if current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            final_idx = data.index.get_loc(final_date)
            holding_days = final_idx - buy_idx + 1  # 包含买入当天
        
        trade_return_pct = ((final_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
        
        # 确保最后一天的浮盈也被记录
        if current_buy_price > 0:
            final_gain_pct = (final_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, final_gain_pct)
            max_price_during_holding = max(max_price_during_holding, final_price)
            min_price_during_holding = min(min_price_during_holding, final_price)
        
        # 计算期末交易回撤和最大本金亏损
        trade_drawdown_pct = 0.0
        if max_price_during_holding > 0:
            trade_drawdown_pct = ((max_price_during_holding - final_price) / max_price_during_holding) * 100
        
        max_capital_loss_pct_final = 0
        if current_buy_price > 0 and min_price_during_holding != float('inf'):
            max_capital_loss_pct_final = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
        
        # 记录期末平仓阶段
        current_trade_stages.append({
            'stage': '期末平仓',
            'date': final_date,
            'price': final_price,
            'ratio': 100.0,
            'reason': '期末平仓'
        })
        
        # 构建完整交易说明
        stage_descriptions = []
        for stage in current_trade_stages:
            stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
        
        full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else '期末平仓'
        
        # 计算保盈天数的实际交易天数
        final_profit_guarantee_days = 0
        if profit_guarantee_date and current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            profit_idx = data.index.get_loc(profit_guarantee_date)
            final_profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
        
        trades.append({
            '买入日期': current_buy_date,
            '卖出日期': final_date,
            '买入价格': current_buy_price,
            '卖出价格': final_price,
            '保盈天数': final_profit_guarantee_days,
            '清仓天数': holding_days,
            '交易收益率(%)': trade_return_pct,
            '最大浮盈(%)': max_gain_during_holding * 100,
            '交易回撤(%)': trade_drawdown_pct,
            '最大本金亏损幅度(%)': max_capital_loss_pct_final,
            '卖出原因': full_sell_reason,
            '卖出比例(%)': 100.0,
            '保证盈利价格': profit_guarantee_price
        })
    
    # 计算统计指标
    total_days = (data.index[-1] - data.index[0]).days
    total_years = total_days / 365.0
    
    total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
    annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 else 0
    
    cumulative_max = portfolio_value.cummax()
    drawdown = (portfolio_value - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()
    
    daily_returns = portfolio_value.pct_change().fillna(0)
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() != 0 else 0
    
    # 交易统计
    num_trades = len(trades)
    win_count = sum(1 for trade in trades if trade['交易收益率(%)'] > 0)
    loss_count = num_trades - win_count
    
    win_rate = win_count / num_trades if num_trades > 0 else 0
    
    total_profit = sum(trade['交易收益率(%)'] for trade in trades if trade['交易收益率(%)'] > 0)
    total_loss = sum(abs(trade['交易收益率(%)']) for trade in trades if trade['交易收益率(%)'] < 0)
    
    avg_profit = total_profit / win_count if win_count > 0 else 0
    avg_loss = total_loss / loss_count if loss_count > 0 else 0
    profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
    
    # 创建结果
    results_df = pd.DataFrame({
        '收盘价': data['收盘'],
        '买入信号': executed_buy_signals,
        '卖出信号': executed_sell_signals,
        '持仓量': positions,
        '现金': cash,
        '组合价值': portfolio_value
    })
    
    stats_dict = {
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{profit_loss_ratio:.2f}",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}"
    }
    
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    return results_df, stats_dict, trade_log_df


def _run_backtest_with_third_high_test2_strategy(stock_code, data, start_date, end_date,
                                               market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                               slippage, stamp_duty_rate, buy_logic="OR", debugger=None):
    """
    第三次创新高-前高买入策略（测试版2-动量止损TEST1），基于原版策略修改止损条件
    
    策略逻辑：
    1. 首次突破信号：记录突破高点但不买入
    2. 二次突破信号：记录突破高点但不买入
    3. 第三次创新高：以前两次突破高点的最高值买入（而非当天收盘价）
    4. 等待期间跌破动量止损TEST1则重置计数
    5. 每天计算保证盈利价格：第二天价格涨到多少时，卖出一半能让成本降到MA30*0.98
    6. 止损条件：收盘价低于动量止损TEST1（在未触发保证盈利前）
    7. 跟踪止盈：触发保证盈利后，收盘价低于MA30*0.98时清仓
    """
    import pandas as pd
    import numpy as np
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 确保必要指标存在（使用BREAKTHROUGH_MOMENTUM_STOP_TEST1）
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP_TEST1', '首次突破信号', '二次突破信号']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        print(f"警告: 缺少必要指标 {missing_indicators}，无法执行第三次创新高-前高买入策略(测试版2)")
        return None, None, None
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 初始化买入信号序列（不直接使用启动突破信号，手动处理）
    buy_signals = pd.Series(0, index=data.index)
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    executed_buy_signals = pd.Series(0, index=data.index)
    executed_sell_signals = pd.Series(0, index=data.index)
    
    # 交易记录
    trades = []
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    
    # 策略状态变量
    has_triggered_profit_guarantee = False  # 是否已触发保证盈利策略
    profit_guarantee_price = 0              # 保证盈利价格
    profit_guarantee_date = None            # 保证盈利触发日期
    max_gain_during_holding = 0.0           # 持仓期间最大浮盈
    max_loss_during_holding = 0.0           # 持仓期间最大浮亏
    max_price_during_holding = 0            # 持仓期间最高价
    min_price_during_holding = float('inf')  # 持仓期间最低价，初始化为无穷大
    
    # 第三次创新高策略专用状态变量（新策略增强版）
    breakthrough_count = 0                  # 突破次数计数器
    highest_price_record = 0                # 记录的总最高价（用于判断第三次创新高）
    first_breakthrough_high = 0             # 首次突破的高点
    second_breakthrough_high = 0            # 二次突破的高点
    waiting_for_third = False               # 是否在等待第三次创新高
    
    # 新增：记录交易过程的变量
    current_trade_stages = []  # 记录当前交易的各个阶段
    
    # 回测主循环
    for i, date in enumerate(data.index):
        if i == 0:
            positions[date] = 0
            cash[date] = initial_capital
            holdings[date] = 0
            portfolio_value[date] = initial_capital
            continue
        
        prev_date = data.index[i-1]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        current_open_price = data.loc[date, '开盘'] if '开盘' in data.columns else data.loc[date, '开盘价'] if '开盘价' in data.columns else current_price
        current_ma30 = data.loc[date, 'MA30']
        current_momentum_stop = data.loc[date, 'BREAKTHROUGH_MOMENTUM_STOP_TEST1']
        
        # 记录第三次创新高策略每日状态（测试版2）
        if debugger and debugger.enable_debug:
            stock_data = data.loc[date].to_dict()
            stock_data['动量止损TEST1'] = current_momentum_stop
            stock_data['MA30'] = current_ma30
            
            # 构建状态描述
            status_info = []
            status_info.append(f"收盘:{current_price:.2f}")
            status_info.append(f"最高:{current_high_price:.2f}")
            status_info.append(f"开盘:{current_open_price:.2f}")
            status_info.append(f"动量止损TEST1:{current_momentum_stop:.2f}")
            status_info.append(f"MA30:{current_ma30:.2f}")
            
            if breakthrough_count > 0:
                status_info.append(f"首次高点:{first_breakthrough_high:.2f}")
            if breakthrough_count > 1:
                status_info.append(f"二次高点:{second_breakthrough_high:.2f}")
                status_info.append(f"历史最高:{highest_price_record:.2f}")
            
            operation = "(测试版2-动量止损TEST1)"
            reason = " | ".join(status_info)
            if positions[prev_date] > 0:
                profit_pct = ((current_price / current_buy_price) - 1) * 100
                reason += f" | 买入成本:{current_buy_price:.2f} | 持仓盈亏:{profit_pct:.2f}%"
            
            debugger.record_third_high_status(
                date.strftime('%Y-%m-%d'), 
                stock_data,
                breakthrough_count,
                first_breakthrough_high,
                second_breakthrough_high,
                waiting_for_third,
                positions[prev_date],
                operation,
                reason
            )
        
        # 默认继承前一天状态
        positions[date] = positions[prev_date]
        cash[date] = cash[prev_date]
        current_position = positions[prev_date]
        
        # 如果有持仓，更新浮盈浮亏和价格跟踪
        if current_position > 0 and current_buy_price > 0:
            current_gain_pct = (current_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct)
            max_loss_during_holding = min(max_loss_during_holding, current_gain_pct)
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price)
            
            # 计算保证盈利价格：卖出一半后，剩余持仓成本等于MA30*0.98
            # 公式：P_tomorrow = 2 * P_cost - MA30*0.98
            if current_ma30 > 0:
                profit_guarantee_price = 2 * current_buy_price - current_ma30 * 0.98
                # 确保保证盈利价格不低于成本价
                profit_guarantee_price = max(profit_guarantee_price, current_buy_price * 1.01)
        
        # 检查卖出条件
        should_sell = False
        sell_reason = ""
        sell_ratio = 100.0  # 默认全部卖出
        
        if current_position > 0:
            # 1. 检查是否触发保证盈利策略
            if not has_triggered_profit_guarantee and current_high_price >= profit_guarantee_price:
                should_sell = True
                sell_ratio = 50.0  # 卖出一半
                sell_reason = f"触发保证盈利策略，最高价 {current_high_price:.2f} 达到目标 {profit_guarantee_price:.2f}，卖出50%"
                has_triggered_profit_guarantee = True
                profit_guarantee_date = date  # 记录保证盈利触发日期
                
                # 记录保证盈利阶段
                current_trade_stages.append({
                    'stage': '保证盈利触发',
                    'date': date,
                    'price': current_price,
                    'ratio': 50.0,
                    'reason': sell_reason
                })
                
                # 记录保证盈利触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'profit_guarantee_trigger', 
                        [{'condition': '保证盈利触发', 'high_price': current_high_price, 'target_price': profit_guarantee_price}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 保证盈利触发: 最高价={current_high_price:.2f}, 目标价={profit_guarantee_price:.2f}")
                
            # 2. 检查止损条件（仅在未触发保证盈利策略时，使用TEST1动量止损）
            elif not has_triggered_profit_guarantee and current_price < current_momentum_stop:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"止损触发，收盘价 {current_price:.2f} 低于动量止损TEST1 {current_momentum_stop:.2f}"
                
                # 记录止损阶段
                current_trade_stages.append({
                    'stage': '止损',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录止损触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'stop_loss_trigger', 
                        [{'condition': '止损触发', 'close_price': current_price, 'momentum_stop': current_momentum_stop}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 止损触发: 收盘价={current_price:.2f}, 止损价TEST1={current_momentum_stop:.2f}")
                
            # 3. 检查跟踪止盈条件（仅在已触发保证盈利策略后）
            elif has_triggered_profit_guarantee and current_price < current_ma30 * 0.98:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"跟踪止盈触发，收盘价 {current_price:.2f} 低于MA30*0.98 {current_ma30 * 0.98:.2f}"
                
                # 记录跟踪止盈阶段
                current_trade_stages.append({
                    'stage': '跟踪止盈',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录跟踪止盈触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'trailing_stop_trigger', 
                        [{'condition': '跟踪止盈触发', 'close_price': current_price, 'ma30_threshold': current_ma30 * 0.98}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跟踪止盈触发: 收盘价={current_price:.2f}, MA30*0.98={current_ma30 * 0.98:.2f}")
        
        # 执行卖出
        if should_sell and current_position > 0:
            # 计算实际卖出股数
            shares_to_sell = int(current_position * (sell_ratio / 100.0))
            if shares_to_sell <= 0:
                shares_to_sell = 1
            elif shares_to_sell > current_position:
                shares_to_sell = current_position
            
            # 执行卖出交易
            sell_price_with_slippage = current_price * (1 - slippage)
            sell_value_amount = shares_to_sell * sell_price_with_slippage
            commission = sell_value_amount * commission_rate
            stamp_duty = sell_value_amount * stamp_duty_rate
            cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
            
            # 更新持仓
            remaining_position = current_position - shares_to_sell
            positions[date] = remaining_position
            
            # 如果完全清仓，生成完整交易记录
            if remaining_position == 0:
                # 计算交易指标 - 使用实际交易天数
                total_holding_days = 0
                profit_guarantee_days = 0
                
                if current_buy_date:
                    # 计算清仓的实际交易天数
                    buy_idx = data.index.get_loc(current_buy_date)
                    sell_idx = data.index.get_loc(date)
                    total_holding_days = sell_idx - buy_idx + 1  # 包含买入当天
                    
                    # 计算保盈天数的实际交易天数
                    if profit_guarantee_date:
                        profit_idx = data.index.get_loc(profit_guarantee_date)
                        profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
                
                trade_return_pct = ((current_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
                
                # 计算交易回撤
                trade_drawdown_pct = 0.0
                if max_price_during_holding > 0:
                    trade_drawdown_pct = ((max_price_during_holding - current_price) / max_price_during_holding) * 100
                
                # 计算最大本金亏损幅度
                max_capital_loss_pct = 0
                if current_buy_price > 0 and min_price_during_holding != float('inf'):
                    max_capital_loss_pct = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
                
                # 构建交易说明
                stage_descriptions = []
                for stage in current_trade_stages:
                    stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
                
                full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else sell_reason
                
                # 记录完整交易
                trades.append({
                    '买入日期': current_buy_date,
                    '卖出日期': date,
                    '买入价格': current_buy_price,
                    '卖出价格': current_price,
                    '保盈天数': profit_guarantee_days,
                    '清仓天数': total_holding_days,
                    '交易收益率(%)': trade_return_pct,
                    '最大浮盈(%)': max_gain_during_holding * 100,
                    '交易回撤(%)': trade_drawdown_pct,
                    '最大本金亏损幅度(%)': max_capital_loss_pct,
                    '卖出原因': full_sell_reason,
                    '卖出比例(%)': 100.0,  # 最终都是100%卖出
                    '保证盈利价格': profit_guarantee_price
                })
                
                # 重置所有状态
                current_position = 0
                current_buy_price = 0
                current_buy_date = None
                has_triggered_profit_guarantee = False
                profit_guarantee_price = 0
                profit_guarantee_date = None
                max_gain_during_holding = 0
                max_loss_during_holding = 0
                max_price_during_holding = 0
                min_price_during_holding = float('inf')
                current_trade_stages = []
                # 清仓时重置突破状态
                breakthrough_count = 0
                waiting_for_third = False
                highest_price_record = 0
                first_breakthrough_high = 0
                second_breakthrough_high = 0
                
            else:
                # 部分卖出后，更新成本价（如果是保证盈利策略触发的卖出）
                if "保证盈利策略" in sell_reason:
                    # 根据策略设计，剩余持仓的成本应该等于MA30*0.98
                    current_buy_price = current_ma30 * 0.98
                
                current_position = remaining_position
            
            executed_sell_signals[date] = 1
        
        # 第三次创新高-前高买入逻辑（核心修改 - 使用TEST1动量止损）
        elif current_position == 0:
            # 检查市场和行业条件是否满足
            market_ok = True
            industry_ok = True
            
            # 如果有市场条件限制，则检查
            if market_conditions:
                market_ok = _check_market_conditions(market_data, date, market_conditions)
            
            # 如果有行业条件限制，则检查  
            if industry_conditions and stock_industry:
                industry_ok = _check_industry_conditions(market_data, date, stock_industry, industry_conditions)
            
            if not market_ok or not industry_ok:
                continue
            
            # 首次突破检测
            if data.loc[date, '首次突破信号'] == 1 and breakthrough_count == 0:
                breakthrough_count = 1
                first_breakthrough_high = data.loc[date, '最高']  # 记录首次突破高点
                highest_price_record = first_breakthrough_high   # 更新总最高价记录
                waiting_for_third = True
                
                # 记录首次突破调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'breakthrough_first', 
                        [{'condition': '首次突破信号', 'value': 1}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 首次突破检测: 突破高点={first_breakthrough_high:.2f}")
                
                # 继承前一天的资产状态（修复资产跳变问题）
                cash[date] = cash[prev_date]
                positions[date] = positions[prev_date]
            
            # 二次突破检测
            elif data.loc[date, '二次突破信号'] == 1 and breakthrough_count == 1:
                breakthrough_count = 2
                second_breakthrough_high = data.loc[date, '最高']  # 记录二次突破高点
                highest_price_record = max(highest_price_record, second_breakthrough_high)  # 更新总最高价记录
                
                # 记录二次突破调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'breakthrough_second', 
                        [{'condition': '二次突破信号', 'value': 1}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 二次突破检测: 突破高点={second_breakthrough_high:.2f}")
                
                # 继承前一天的资产状态（修复资产跳变问题）
                cash[date] = cash[prev_date]
                positions[date] = positions[prev_date]
            
            # 检查动量止损重置条件（适用于所有等待状态 - 修复BUG - 使用TEST1动量止损）
            if breakthrough_count > 0 and waiting_for_third and positions[prev_date] == 0:
                if data.loc[date, '收盘'] < current_momentum_stop:
                    # 跌破止损，重置计数
                    old_breakthrough_count = breakthrough_count
                    breakthrough_count = 0
                    waiting_for_third = False
                    highest_price_record = 0
                    first_breakthrough_high = 0
                    second_breakthrough_high = 0
                    
                    # 记录重置调试信息
                    if debugger and debugger.enable_debug:
                        stock_data = data.loc[date].to_dict()
                        debugger.record_signal_check(
                            date.strftime('%Y-%m-%d'), 'breakthrough_reset', 
                            [{'condition': '跌破动量止损TEST1', 'close_price': current_price, 'momentum_stop': current_momentum_stop, 'breakthrough_count_before': old_breakthrough_count}],
                            [True], 0, stock_data
                        )
                        print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跌破止损重置: 收盘={current_price:.2f}, 止损TEST1={current_momentum_stop:.2f}, 重置前突破计数={old_breakthrough_count}")
                    
                    # 在continue前执行资产计算（修复资产跳变问题）
                    holdings[date] = positions[date] * current_price
                    portfolio_value[date] = cash[date] + holdings[date]
                    continue
            
            # 等待第三次创新高（只有在没有被重置的情况下才检查）
            if breakthrough_count == 2 and waiting_for_third:
                # 检查是否创新高（必须超过之前记录的最高价）
                if data.loc[date, '最高'] > highest_price_record:
                    # 第三次创新高，执行买入
                    # 核心修改：使用前两次突破高点的最高值作为买入价格，但如果开盘价更高则用开盘价
                    target_buy_price = max(first_breakthrough_high, second_breakthrough_high)
                    
                    # 如果开盘价高于目标买入价格，说明跳空高开，使用开盘价买入
                    if current_open_price > target_buy_price:
                        buy_price = current_open_price
                    else:
                        buy_price = target_buy_price
                    
                    buy_price_with_slippage = buy_price * (1 + slippage)
                    max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
                    
                    if max_shares > 0:
                        buy_value_amount = max_shares * buy_price_with_slippage
                        commission = buy_value_amount * commission_rate
                        total_cost = buy_value_amount + commission
                        
                        if total_cost <= cash[prev_date]:
                            cash[date] = cash[prev_date] - total_cost
                            positions[date] = max_shares
                            current_position = max_shares
                            current_buy_price = buy_price  # 使用前两次突破高点作为成本价
                            current_buy_date = date
                            
                            # 重置状态变量
                            has_triggered_profit_guarantee = False
                            profit_guarantee_price = 0
                            profit_guarantee_date = None
                            max_gain_during_holding = 0
                            max_loss_during_holding = 0
                            max_price_during_holding = current_price
                            min_price_during_holding = current_price
                            current_trade_stages = []
                            
                            # 不在买入时重置突破计数，保持为2，与strategy_signals.py保持一致
                            
                            executed_buy_signals[date] = 1
                            
                            # 记录第三次创新高买入调试信息
                            if debugger and debugger.enable_debug:
                                stock_data = data.loc[date].to_dict()
                                debugger.record_third_high_buy_signal(
                                    date.strftime('%Y-%m-%d'),
                                    stock_data,
                                    data.loc[date, '最高'],
                                    target_buy_price,
                                    buy_price,
                                    max_shares
                                )
        
        # 更新持仓市值和组合价值
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    # 如果最后仍有持仓，按最后价格平仓
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        # 计算实际交易天数
        holding_days = 0
        if current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            final_idx = data.index.get_loc(final_date)
            holding_days = final_idx - buy_idx + 1  # 包含买入当天
        
        trade_return_pct = ((final_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
        
        # 确保最后一天的浮盈也被记录
        if current_buy_price > 0:
            final_gain_pct = (final_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, final_gain_pct)
            max_price_during_holding = max(max_price_during_holding, final_price)
            min_price_during_holding = min(min_price_during_holding, final_price)
        
        # 计算期末交易回撤和最大本金亏损
        trade_drawdown_pct = 0.0
        if max_price_during_holding > 0:
            trade_drawdown_pct = ((max_price_during_holding - final_price) / max_price_during_holding) * 100
        
        max_capital_loss_pct_final = 0
        if current_buy_price > 0 and min_price_during_holding != float('inf'):
            max_capital_loss_pct_final = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
        
        # 记录期末平仓阶段
        current_trade_stages.append({
            'stage': '期末平仓',
            'date': final_date,
            'price': final_price,
            'ratio': 100.0,
            'reason': '期末平仓'
        })
        
        # 构建完整交易说明
        stage_descriptions = []
        for stage in current_trade_stages:
            stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
        
        full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else '期末平仓'
        
        # 计算保盈天数的实际交易天数
        final_profit_guarantee_days = 0
        if profit_guarantee_date and current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            profit_idx = data.index.get_loc(profit_guarantee_date)
            final_profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
        
        trades.append({
            '买入日期': current_buy_date,
            '卖出日期': final_date,
            '买入价格': current_buy_price,
            '卖出价格': final_price,
            '保盈天数': final_profit_guarantee_days,
            '清仓天数': holding_days,
            '交易收益率(%)': trade_return_pct,
            '最大浮盈(%)': max_gain_during_holding * 100,
            '交易回撤(%)': trade_drawdown_pct,
            '最大本金亏损幅度(%)': max_capital_loss_pct_final,
            '卖出原因': full_sell_reason,
            '卖出比例(%)': 100.0,
            '保证盈利价格': profit_guarantee_price
        })
    
    # 计算统计指标
    total_days = (data.index[-1] - data.index[0]).days
    total_years = total_days / 365.0
    
    total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
    annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 else 0
    
    cumulative_max = portfolio_value.cummax()
    drawdown = (portfolio_value - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()
    
    daily_returns = portfolio_value.pct_change().fillna(0)
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() != 0 else 0
    
    # 交易统计
    num_trades = len(trades)
    win_count = sum(1 for trade in trades if trade['交易收益率(%)'] > 0)
    loss_count = num_trades - win_count
    
    win_rate = win_count / num_trades if num_trades > 0 else 0
    
    total_profit = sum(trade['交易收益率(%)'] for trade in trades if trade['交易收益率(%)'] > 0)
    total_loss = sum(abs(trade['交易收益率(%)']) for trade in trades if trade['交易收益率(%)'] < 0)
    
    avg_profit = total_profit / win_count if win_count > 0 else 0
    avg_loss = total_loss / loss_count if loss_count > 0 else 0
    profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
    
    # 创建结果
    results_df = pd.DataFrame({
        '收盘价': data['收盘'],
        '买入信号': executed_buy_signals,
        '卖出信号': executed_sell_signals,
        '持仓量': positions,
        '现金': cash,
        '组合价值': portfolio_value
    })
    
    stats_dict = {
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{profit_loss_ratio:.2f}",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}"
    }
    
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    return results_df, stats_dict, trade_log_df


def _run_backtest_with_third_high_test3_strategy(stock_code, data, start_date, end_date,
                                               market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                               slippage, stamp_duty_rate, buy_logic="OR", debugger=None):
    """
    第三次创新高-前高买入策略（测试版3），修改卖出条件
    
    策略逻辑：
    1. 买入逻辑同测试版2
    2. 卖出条件：ADX下降 AND AO下降 AND 收盘价 < 突破动量止损
    """
    import pandas as pd
    import numpy as np
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 确保必要指标存在
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP_TEST1', '首次突破信号', '二次突破信号', 'ADX', 'AO']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        print(f"警告: 缺少必要指标 {missing_indicators}，无法执行第三次创新高-前高买入策略(测试版3)")
        return None, None, None
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 初始化买入信号序列（不直接使用启动突破信号，手动处理）
    buy_signals = pd.Series(0, index=data.index)
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    executed_buy_signals = pd.Series(0, index=data.index)
    executed_sell_signals = pd.Series(0, index=data.index)
    
    # 交易记录
    trades = []
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    
    # 策略状态变量
    has_triggered_profit_guarantee = False
    profit_guarantee_price = 0
    profit_guarantee_date = None
    max_gain_during_holding = 0.0
    max_loss_during_holding = 0.0
    max_price_during_holding = 0
    min_price_during_holding = float('inf')
    
    # 第三次创新高策略专用状态变量
    breakthrough_count = 0
    highest_price_record = 0
    first_breakthrough_high = 0
    second_breakthrough_high = 0
    waiting_for_third = False
    
    current_trade_stages = []
    
    # 回测主循环
    for i, date in enumerate(data.index):
        if i == 0:
            positions[date] = 0
            cash[date] = initial_capital
            holdings[date] = 0
            portfolio_value[date] = initial_capital
            continue
        
        prev_date = data.index[i-1]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        current_open_price = data.loc[date, '开盘'] if '开盘' in data.columns else data.loc[date, '开盘价'] if '开盘价' in data.columns else current_price
        current_ma30 = data.loc[date, 'MA30']
        current_momentum_stop = data.loc[date, 'BREAKTHROUGH_MOMENTUM_STOP_TEST1']
        
        # 默认继承前一天状态
        positions[date] = positions[prev_date]
        cash[date] = cash[prev_date]
        current_position = positions[prev_date]
        
        if current_position > 0 and current_buy_price > 0:
            current_gain_pct = (current_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct)
            max_loss_during_holding = min(max_loss_during_holding, current_gain_pct)
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price)
            
            if current_ma30 > 0:
                profit_guarantee_price = 2 * current_buy_price - current_ma30 * 0.98
                profit_guarantee_price = max(profit_guarantee_price, current_buy_price * 1.01)
        
        # 检查卖出条件
        should_sell = False
        sell_reason = ""
        sell_ratio = 100.0
        
        if current_position > 0:
            # 新的卖出逻辑
            adx_is_decreasing = data.loc[date, 'ADX'] < data.loc[prev_date, 'ADX']
            ao_is_decreasing = data.loc[date, 'AO'] < data.loc[prev_date, 'AO']
            price_below_stop = current_price < current_momentum_stop

            if adx_is_decreasing and ao_is_decreasing and price_below_stop:
                should_sell = True
                sell_reason = f"联合卖出: ADX下降, AO下降, 且价格低于动量止损({current_momentum_stop:.2f})"
                current_trade_stages.append({
                    'stage': '联合卖出',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })

        # 执行卖出
        if should_sell and current_position > 0:
            shares_to_sell = current_position
            sell_price_with_slippage = current_price * (1 - slippage)
            sell_value_amount = shares_to_sell * sell_price_with_slippage
            commission = sell_value_amount * commission_rate
            stamp_duty = sell_value_amount * stamp_duty_rate
            cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
            
            positions[date] = 0
            
            total_holding_days = 0
            if current_buy_date:
                buy_idx = data.index.get_loc(current_buy_date)
                sell_idx = data.index.get_loc(date)
                total_holding_days = sell_idx - buy_idx + 1
            
            trade_return_pct = ((current_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
            
            trade_drawdown_pct = 0.0
            if max_price_during_holding > 0:
                trade_drawdown_pct = ((max_price_during_holding - current_price) / max_price_during_holding) * 100
            
            max_capital_loss_pct = 0
            if current_buy_price > 0 and min_price_during_holding != float('inf'):
                max_capital_loss_pct = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
            
            stage_descriptions = [f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)" for stage in current_trade_stages]
            full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else sell_reason
            
            trades.append({
                '买入日期': current_buy_date,
                '卖出日期': date,
                '买入价格': current_buy_price,
                '卖出价格': current_price,
                '保盈天数': 0,
                '清仓天数': total_holding_days,
                '交易收益率(%)': trade_return_pct,
                '最大浮盈(%)': max_gain_during_holding * 100,
                '交易回撤(%)': trade_drawdown_pct,
                '最大本金亏损幅度(%)': max_capital_loss_pct,
                '卖出原因': full_sell_reason,
                '卖出比例(%)': 100.0,
                '保证盈利价格': 0
            })
            
            current_position = 0
            current_buy_price = 0
            current_buy_date = None
            has_triggered_profit_guarantee = False
            profit_guarantee_price = 0
            profit_guarantee_date = None
            max_gain_during_holding = 0
            max_loss_during_holding = 0
            max_price_during_holding = 0
            min_price_during_holding = float('inf')
            current_trade_stages = []
            breakthrough_count = 0
            waiting_for_third = False
            highest_price_record = 0
            first_breakthrough_high = 0
            second_breakthrough_high = 0
            
            executed_sell_signals[date] = 1
        
        # 买入逻辑 (与test2一致)
        elif current_position == 0:
            market_ok = _check_market_conditions(market_data, date, market_conditions) if market_conditions else True
            industry_ok = _check_industry_conditions(market_data, date, stock_industry, industry_conditions) if industry_conditions and stock_industry else True
            
            if not market_ok or not industry_ok:
                continue

            if data.loc[date, '首次突破信号'] == 1 and breakthrough_count == 0:
                breakthrough_count = 1
                first_breakthrough_high = data.loc[date, '最高']
                highest_price_record = first_breakthrough_high
                waiting_for_third = True
            elif data.loc[date, '二次突破信号'] == 1 and breakthrough_count == 1:
                breakthrough_count = 2
                second_breakthrough_high = data.loc[date, '最高']
                highest_price_record = max(highest_price_record, second_breakthrough_high)
            
            if breakthrough_count > 0 and waiting_for_third and positions[prev_date] == 0:
                if data.loc[date, '收盘'] < current_momentum_stop:
                    breakthrough_count = 0
                    waiting_for_third = False
                    highest_price_record = 0
                    first_breakthrough_high = 0
                    second_breakthrough_high = 0
            
            if breakthrough_count == 2 and waiting_for_third:
                if data.loc[date, '最高'] > highest_price_record:
                    target_buy_price = max(first_breakthrough_high, second_breakthrough_high)
                    buy_price = max(target_buy_price, current_open_price)
                    
                    buy_price_with_slippage = buy_price * (1 + slippage)
                    max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
                    
                    if max_shares > 0:
                        buy_value_amount = max_shares * buy_price_with_slippage
                        commission = buy_value_amount * commission_rate
                        total_cost = buy_value_amount + commission
                        
                        if total_cost <= cash[prev_date]:
                            cash[date] = cash[prev_date] - total_cost
                            positions[date] = max_shares
                            current_position = max_shares
                            current_buy_price = buy_price
                            current_buy_date = date
                            
                            has_triggered_profit_guarantee = False
                            profit_guarantee_price = 0
                            profit_guarantee_date = None
                            max_gain_during_holding = 0
                            max_loss_during_holding = 0
                            max_price_during_holding = current_price
                            min_price_during_holding = current_price
                            current_trade_stages = []
                            
                            executed_buy_signals[date] = 1
        
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        holding_days = (final_date - current_buy_date).days + 1 if current_buy_date else 0
        trade_return_pct = ((final_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
        
        if current_buy_price > 0:
            final_gain_pct = (final_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, final_gain_pct)
            max_price_during_holding = max(max_price_during_holding, final_price)
            min_price_during_holding = min(min_price_during_holding, final_price)
        
        trade_drawdown_pct = ((max_price_during_holding - final_price) / max_price_during_holding) * 100 if max_price_during_holding > 0 else 0
        max_capital_loss_pct_final = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100) if current_buy_price > 0 and min_price_during_holding != float('inf') else 0
        
        trades.append({
            '买入日期': current_buy_date,
            '卖出日期': final_date,
            '买入价格': current_buy_price,
            '卖出价格': final_price,
            '保盈天数': 0,
            '清仓天数': holding_days,
            '交易收益率(%)': trade_return_pct,
            '最大浮盈(%)': max_gain_during_holding * 100,
            '交易回撤(%)': trade_drawdown_pct,
            '最大本金亏损幅度(%)': max_capital_loss_pct_final,
            '卖出原因': '期末平仓',
            '卖出比例(%)': 100.0,
            '保证盈利价格': 0
        })

    total_days = (data.index[-1] - data.index[0]).days
    total_years = total_days / 365.0
    
    total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
    annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 else 0
    
    cumulative_max = portfolio_value.cummax()
    drawdown = (portfolio_value - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()
    
    daily_returns = portfolio_value.pct_change().fillna(0)
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() != 0 else 0
    
    num_trades = len(trades)
    win_count = sum(1 for trade in trades if trade['交易收益率(%)'] > 0)
    loss_count = num_trades - win_count
    win_rate = win_count / num_trades if num_trades > 0 else 0
    
    total_profit = sum(trade['交易收益率(%)'] for trade in trades if trade['交易收益率(%)'] > 0)
    total_loss = sum(abs(trade['交易收益率(%)']) for trade in trades if trade['交易收益率(%)'] < 0)
    
    avg_profit = total_profit / win_count if win_count > 0 else 0
    avg_loss = total_loss / loss_count if loss_count > 0 else 0
    profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
    
    results_df = pd.DataFrame({
        '收盘价': data['收盘'],
        '买入信号': executed_buy_signals,
        '卖出信号': executed_sell_signals,
        '持仓量': positions,
        '现金': cash,
        '组合价值': portfolio_value
    })
    
    stats_dict = {
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{profit_loss_ratio:.2f}",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}"
    }
    
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    return results_df, stats_dict, trade_log_df

def _run_backtest_with_third_high_test1_strategy(stock_code, data, start_date, end_date,
                                               market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                               slippage, stamp_duty_rate, buy_logic="OR", debugger=None):
    """
    第三次创新高-前高买入策略（测试版1-无回撤），融合两个变形策略
    
    策略逻辑：
    1. 使用首次突破信号_测试1：记录突破高点但不买入
    2. 使用二次突破信号_测试1：记录突破高点但不买入  
    3. 第三次创新高：以前两次突破高点的最高值买入（而非当天收盘价）
    4. 等待期间跌破动量止损则重置计数
    5. 每天计算保证盈利价格：第二天价格涨到多少时，卖出一半能让成本降到MA30*0.98
    6. 止损条件：收盘价低于动量止损（在未触发保证盈利前）
    7. 跟踪止盈：触发保证盈利后，收盘价低于MA30*0.98时清仓
    """
    import pandas as pd
    import numpy as np
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 计算测试版1信号
    from utils.technical_indicators import TechnicalIndicators
    data = TechnicalIndicators.calculate_startup_signal_test1(data)
    
    # 确保必要指标存在（使用测试版1信号）
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP', '首次突破信号_测试1', '二次突破信号_测试1']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        print(f"警告: 缺少必要指标 {missing_indicators}，无法执行第三次创新高-前高买入策略(测试版1-无回撤)")
        return None, None, None
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 初始化买入信号序列（不直接使用启动突破信号，手动处理）
    buy_signals = pd.Series(0, index=data.index)
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    executed_buy_signals = pd.Series(0, index=data.index)
    executed_sell_signals = pd.Series(0, index=data.index)
    
    # 交易记录
    trades = []
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    
    # 策略状态变量
    has_triggered_profit_guarantee = False  # 是否已触发保证盈利策略
    profit_guarantee_price = 0              # 保证盈利价格
    profit_guarantee_date = None            # 保证盈利触发日期
    max_gain_during_holding = 0.0           # 持仓期间最大浮盈
    max_loss_during_holding = 0.0           # 持仓期间最大浮亏
    max_price_during_holding = 0            # 持仓期间最高价
    min_price_during_holding = float('inf')  # 持仓期间最低价，初始化为无穷大
    
    # 第三次创新高策略专用状态变量（新策略增强版 - 使用测试1信号）
    breakthrough_count = 0                  # 突破次数计数器
    highest_price_record = 0                # 记录的总最高价（用于判断第三次创新高）
    first_breakthrough_high = 0             # 首次突破的高点
    second_breakthrough_high = 0            # 二次突破的高点
    waiting_for_third = False               # 是否在等待第三次创新高
    
    # 新增：记录交易过程的变量
    current_trade_stages = []  # 记录当前交易的各个阶段
    
    # 回测主循环
    for i, date in enumerate(data.index):
        if i == 0:
            positions[date] = 0
            cash[date] = initial_capital
            holdings[date] = 0
            portfolio_value[date] = initial_capital
            continue
        
        prev_date = data.index[i-1]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        current_open_price = data.loc[date, '开盘'] if '开盘' in data.columns else data.loc[date, '开盘价'] if '开盘价' in data.columns else current_price
        current_ma30 = data.loc[date, 'MA30']
        current_momentum_stop = data.loc[date, 'BREAKTHROUGH_MOMENTUM_STOP']
        
        # 记录第三次创新高策略每日状态(测试版1)
        if debugger and debugger.enable_debug:
            stock_data = data.loc[date].to_dict()
            stock_data['动量止损'] = current_momentum_stop
            stock_data['MA30'] = current_ma30
            
            # 构建状态描述(测试版1)
            status_info = []
            status_info.append(f"收盘:{current_price:.2f}")
            status_info.append(f"最高:{current_high_price:.2f}")
            status_info.append(f"开盘:{current_open_price:.2f}")
            status_info.append(f"动量止损:{current_momentum_stop:.2f}")
            status_info.append(f"MA30:{current_ma30:.2f}")
            status_info.append(f"首次突破信号_测试1:{data.loc[date, '首次突破信号_测试1']}")
            status_info.append(f"二次突破信号_测试1:{data.loc[date, '二次突破信号_测试1']}")
            
            if breakthrough_count > 0:
                status_info.append(f"首次高点:{first_breakthrough_high:.2f}")
            if breakthrough_count > 1:
                status_info.append(f"二次高点:{second_breakthrough_high:.2f}")
                status_info.append(f"历史最高:{highest_price_record:.2f}")
            
            operation = "(测试版1)"
            reason = " | ".join(status_info)
            if positions[prev_date] > 0:
                profit_pct = ((current_price / current_buy_price) - 1) * 100
                reason += f" | 买入成本:{current_buy_price:.2f} | 持仓盈亏:{profit_pct:.2f}%"
            
            debugger.record_third_high_status(
                date.strftime('%Y-%m-%d'), 
                stock_data,
                breakthrough_count,
                first_breakthrough_high,
                second_breakthrough_high,
                waiting_for_third,
                positions[prev_date],
                operation,
                reason
            )
        
        # 默认继承前一天状态
        positions[date] = positions[prev_date]
        cash[date] = cash[prev_date]
        current_position = positions[prev_date]
        
        # 如果有持仓，更新浮盈浮亏和价格跟踪
        if current_position > 0 and current_buy_price > 0:
            current_gain_pct = (current_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct)
            max_loss_during_holding = min(max_loss_during_holding, current_gain_pct)
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price)
            
            # 计算保证盈利价格：卖出一半后，剩余持仓成本等于MA30*0.98
            # 公式：P_tomorrow = 2 * P_cost - MA30*0.98
            if current_ma30 > 0:
                profit_guarantee_price = 2 * current_buy_price - current_ma30 * 0.98
                # 确保保证盈利价格不低于成本价
                profit_guarantee_price = max(profit_guarantee_price, current_buy_price * 1.01)
        
        # 检查卖出条件
        should_sell = False
        sell_reason = ""
        sell_ratio = 100.0  # 默认全部卖出
        
        if current_position > 0:
            # 1. 检查是否触发保证盈利策略
            if not has_triggered_profit_guarantee and current_high_price >= profit_guarantee_price:
                should_sell = True
                sell_ratio = 50.0  # 卖出一半
                sell_reason = f"触发保证盈利策略，最高价 {current_high_price:.2f} 达到目标 {profit_guarantee_price:.2f}，卖出50%"
                has_triggered_profit_guarantee = True
                profit_guarantee_date = date  # 记录保证盈利触发日期
                
                # 记录保证盈利阶段
                current_trade_stages.append({
                    'stage': '保证盈利触发',
                    'date': date,
                    'price': current_price,
                    'ratio': 50.0,
                    'reason': sell_reason
                })
                
                # 记录保证盈利触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'profit_guarantee_trigger', 
                        [{'condition': '保证盈利触发', 'high_price': current_high_price, 'target_price': profit_guarantee_price}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 保证盈利触发: 最高价={current_high_price:.2f}, 目标价={profit_guarantee_price:.2f}")
                
            # 2. 检查止损条件（仅在未触发保证盈利策略时）
            elif not has_triggered_profit_guarantee and current_price < current_momentum_stop:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"止损触发，收盘价 {current_price:.2f} 低于动量止损 {current_momentum_stop:.2f}"
                
                # 记录止损阶段
                current_trade_stages.append({
                    'stage': '止损',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录止损触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'stop_loss_trigger', 
                        [{'condition': '止损触发', 'close_price': current_price, 'momentum_stop': current_momentum_stop}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 止损触发: 收盘价={current_price:.2f}, 止损价={current_momentum_stop:.2f}")
                
            # 3. 检查跟踪止盈条件（仅在已触发保证盈利策略后）
            elif has_triggered_profit_guarantee and current_price < current_ma30 * 0.98:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"跟踪止盈触发，收盘价 {current_price:.2f} 低于MA30*0.98 {current_ma30 * 0.98:.2f}"
                
                # 记录跟踪止盈阶段
                current_trade_stages.append({
                    'stage': '跟踪止盈',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录跟踪止盈触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'trailing_stop_trigger', 
                        [{'condition': '跟踪止盈触发', 'close_price': current_price, 'ma30_threshold': current_ma30 * 0.98}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跟踪止盈触发: 收盘价={current_price:.2f}, MA30*0.98={current_ma30 * 0.98:.2f}")
        
        # 执行卖出
        if should_sell and current_position > 0:
            # 计算实际卖出股数
            shares_to_sell = int(current_position * (sell_ratio / 100.0))
            if shares_to_sell <= 0:
                shares_to_sell = 1
            elif shares_to_sell > current_position:
                shares_to_sell = current_position
            
            # 执行卖出交易
            sell_price_with_slippage = current_price * (1 - slippage)
            sell_value_amount = shares_to_sell * sell_price_with_slippage
            commission = sell_value_amount * commission_rate
            stamp_duty = sell_value_amount * stamp_duty_rate
            cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
            
            # 更新持仓
            remaining_position = current_position - shares_to_sell
            positions[date] = remaining_position
            
            # 如果完全清仓，生成完整交易记录
            if remaining_position == 0:
                # 计算交易指标 - 使用实际交易天数
                total_holding_days = 0
                profit_guarantee_days = 0
                
                if current_buy_date:
                    # 计算清仓的实际交易天数
                    buy_idx = data.index.get_loc(current_buy_date)
                    sell_idx = data.index.get_loc(date)
                    total_holding_days = sell_idx - buy_idx + 1  # 包含买入当天
                    
                    # 计算保盈天数的实际交易天数
                    if profit_guarantee_date:
                        profit_idx = data.index.get_loc(profit_guarantee_date)
                        profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
                
                trade_return_pct = ((current_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
                
                # 计算交易回撤
                trade_drawdown_pct = 0.0
                if max_price_during_holding > 0:
                    trade_drawdown_pct = ((max_price_during_holding - current_price) / max_price_during_holding) * 100
                
                # 计算最大本金亏损幅度
                max_capital_loss_pct = 0
                if current_buy_price > 0 and min_price_during_holding != float('inf'):
                    max_capital_loss_pct = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
                
                # 构建交易说明
                stage_descriptions = []
                for stage in current_trade_stages:
                    stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
                
                full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else sell_reason
                
                # 记录完整交易
                trades.append({
                    '买入日期': current_buy_date,
                    '卖出日期': date,
                    '买入价格': current_buy_price,
                    '卖出价格': current_price,
                    '保盈天数': profit_guarantee_days,
                    '清仓天数': total_holding_days,
                    '交易收益率(%)': trade_return_pct,
                    '最大浮盈(%)': max_gain_during_holding * 100,
                    '交易回撤(%)': trade_drawdown_pct,
                    '最大本金亏损幅度(%)': max_capital_loss_pct,
                    '卖出原因': full_sell_reason,
                    '卖出比例(%)': 100.0,  # 最终都是100%卖出
                    '保证盈利价格': profit_guarantee_price
                })
                
                # 重置所有状态
                current_position = 0
                current_buy_price = 0
                current_buy_date = None
                has_triggered_profit_guarantee = False
                profit_guarantee_price = 0
                profit_guarantee_date = None
                max_gain_during_holding = 0
                max_loss_during_holding = 0
                max_price_during_holding = 0
                min_price_during_holding = float('inf')
                current_trade_stages = []
                # 清仓时重置突破状态
                breakthrough_count = 0
                waiting_for_third = False
                highest_price_record = 0
                first_breakthrough_high = 0
                second_breakthrough_high = 0
                
            else:
                # 部分卖出后，更新成本价（如果是保证盈利策略触发的卖出）
                if "保证盈利策略" in sell_reason:
                    # 根据策略设计，剩余持仓的成本应该等于MA30*0.98
                    current_buy_price = current_ma30 * 0.98
                
                current_position = remaining_position
            
            executed_sell_signals[date] = 1
        
        # 第三次创新高-前高买入逻辑（核心修改 - 使用测试1信号）
        elif current_position == 0:
            # 检查市场和行业条件是否满足
            market_ok = True
            industry_ok = True
            
            # 如果有市场条件限制，则检查
            if market_conditions:
                market_ok = _check_market_conditions(market_data, date, market_conditions)
            
            # 如果有行业条件限制，则检查  
            if industry_conditions and stock_industry:
                industry_ok = _check_industry_conditions(market_data, date, stock_industry, industry_conditions)
            
            if not market_ok or not industry_ok:
                continue
            
            # 首次突破检测（使用测试1版本信号）
            if data.loc[date, '首次突破信号_测试1'] == 1 and breakthrough_count == 0:
                breakthrough_count = 1
                first_breakthrough_high = data.loc[date, '最高']  # 记录首次突破高点
                highest_price_record = first_breakthrough_high   # 更新总最高价记录
                waiting_for_third = True
                # 不买入，但继续执行资产计算
            
            # 二次突破检测（使用测试1版本信号）
            elif data.loc[date, '二次突破信号_测试1'] == 1 and breakthrough_count == 1:
                breakthrough_count = 2
                second_breakthrough_high = data.loc[date, '最高']  # 记录二次突破高点
                highest_price_record = max(highest_price_record, second_breakthrough_high)  # 更新总最高价记录
                # 不买入，但继续执行资产计算
            
            # 检查动量止损重置条件（适用于所有等待状态 - 修复BUG）
            if breakthrough_count > 0 and waiting_for_third and positions[prev_date] == 0:
                if data.loc[date, '收盘'] < current_momentum_stop:
                    # 跌破止损，重置计数
                    old_breakthrough_count = breakthrough_count
                    breakthrough_count = 0
                    waiting_for_third = False
                    highest_price_record = 0
                    first_breakthrough_high = 0
                    second_breakthrough_high = 0
                    
                    # 记录重置调试信息
                    if debugger and debugger.enable_debug:
                        stock_data = data.loc[date].to_dict()
                        debugger.record_signal_check(
                            date.strftime('%Y-%m-%d'), 'breakthrough_reset', 
                            [{'condition': '跌破动量止损', 'close_price': current_price, 'momentum_stop': current_momentum_stop, 'breakthrough_count_before': old_breakthrough_count}],
                            [True], 0, stock_data
                        )
                        print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跌破止损重置: 收盘={current_price:.2f}, 止损={current_momentum_stop:.2f}, 重置前突破计数={old_breakthrough_count}")
                    
                    # 在continue前执行资产计算（修复资产跳变问题）
                    holdings[date] = positions[date] * current_price
                    portfolio_value[date] = cash[date] + holdings[date]
                    continue
            
            # 等待第三次创新高（只有在没有被重置的情况下才检查）
            if breakthrough_count == 2 and waiting_for_third:
                # 检查是否创新高（必须超过之前记录的最高价）
                if data.loc[date, '最高'] > highest_price_record:
                    # 第三次创新高，执行买入
                    # 核心修改：使用前两次突破高点的最高值作为买入价格，但如果开盘价更高则用开盘价
                    target_buy_price = max(first_breakthrough_high, second_breakthrough_high)
                    
                    # 如果开盘价高于目标买入价格，说明跳空高开，使用开盘价买入
                    if current_open_price > target_buy_price:
                        buy_price = current_open_price
                    else:
                        buy_price = target_buy_price
                    
                    buy_price_with_slippage = buy_price * (1 + slippage)
                    max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
                    
                    if max_shares > 0:
                        buy_value_amount = max_shares * buy_price_with_slippage
                        commission = buy_value_amount * commission_rate
                        total_cost = buy_value_amount + commission
                        
                        if total_cost <= cash[prev_date]:
                            cash[date] = cash[prev_date] - total_cost
                            positions[date] = max_shares
                            current_position = max_shares
                            current_buy_price = buy_price  # 使用前两次突破高点作为成本价
                            current_buy_date = date
                            
                            # 重置状态变量
                            has_triggered_profit_guarantee = False
                            profit_guarantee_price = 0
                            profit_guarantee_date = None
                            max_gain_during_holding = 0
                            max_loss_during_holding = 0
                            max_price_during_holding = current_price
                            min_price_during_holding = current_price
                            current_trade_stages = []
                            
                            # 不在买入时重置突破计数，保持为2，与strategy_signals.py保持一致
                            
                            executed_buy_signals[date] = 1
                            
                            # 记录第三次创新高买入调试信息
                            if debugger and debugger.enable_debug:
                                stock_data = data.loc[date].to_dict()
                                debugger.record_third_high_buy_signal(
                                    date.strftime('%Y-%m-%d'),
                                    stock_data,
                                    data.loc[date, '最高'],
                                    target_buy_price,
                                    buy_price,
                                    max_shares
                                )
        
        # 在所有交易逻辑完成后，更新持仓市值和组合价值
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    # 如果最后仍有持仓，按最后价格平仓
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        # 模拟最后清仓
        final_value = current_position * final_price
        cash.iloc[-1] = cash.iloc[-1] + final_value
        positions.iloc[-1] = 0
        holdings.iloc[-1] = 0
        portfolio_value.iloc[-1] = cash.iloc[-1]
        
        # 添加最终清仓记录
        if current_buy_date:
            final_return_pct = ((final_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
            trades.append({
                '买入日期': current_buy_date,
                '卖出日期': final_date,
                '买入价格': current_buy_price,
                '卖出价格': final_price,
                '保盈天数': 0,
                '清仓天数': 0,
                '交易收益率(%)': final_return_pct,
                '最大浮盈(%)': max_gain_during_holding * 100,
                '交易回撤(%)': 0,
                '最大本金亏损幅度(%)': 0,
                '卖出原因': '期末强制清仓',
                '卖出比例(%)': 100.0,
                '保证盈利价格': profit_guarantee_price
            })
    
    # 构建回测结果
    results_df = pd.DataFrame({
        '收盘价': data['收盘'],
        '买入信号': executed_buy_signals,
        '卖出信号': executed_sell_signals,
        '持仓量': positions,
        '现金': cash,
        '组合价值': portfolio_value
    })
    
    # 计算统计指标
    final_portfolio = portfolio_value.iloc[-1]
    total_return = (final_portfolio / initial_capital) - 1
    
    # 计算年化收益率
    days_count = len(data)
    annual_return = (1 + total_return) ** (252 / days_count) - 1 if days_count > 0 else 0
    
    # 计算最大回撤
    running_max = portfolio_value.expanding().max()
    drawdowns = (portfolio_value - running_max) / running_max
    max_drawdown = abs(drawdowns.min()) if not drawdowns.empty else 0
    
    # 计算Sharpe比率
    daily_returns = portfolio_value.pct_change().dropna()
    if len(daily_returns) > 1 and daily_returns.std() != 0:
        sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252)
    else:
        sharpe_ratio = 0
    
    # 交易统计
    num_trades = len(trades)
    winning_trades = len([t for t in trades if t['交易收益率(%)'] > 0]) if trades else 0
    win_rate = winning_trades / num_trades if num_trades > 0 else 0
    
    # 平均盈利和亏损
    profitable_trades = [t['交易收益率(%)'] for t in trades if t['交易收益率(%)'] > 0]
    losing_trades = [t['交易收益率(%)'] for t in trades if t['交易收益率(%)'] <= 0]
    
    avg_profit = np.mean(profitable_trades) if profitable_trades else 0
    avg_loss = abs(np.mean(losing_trades)) if losing_trades else 0
    
    stats_dict = {
        '策略类型': '第三次创新高-前高买入策略(测试版1-无回撤)',
        '期末组合价值': f"{final_portfolio:.2f}",
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{avg_profit / avg_loss:.2f}" if avg_loss > 0 else "无亏损",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}"
    }
    
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    return results_df, stats_dict, trade_log_df


def _run_backtest_with_third_high_test1_strategy(stock_code, data, start_date, end_date,
                                               market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                               slippage, stamp_duty_rate, buy_logic="OR", debugger=None):
    """
    第三次创新高-前高买入策略（测试版1-无回撤），融合两个变形策略
    
    策略逻辑：
    1. 使用首次突破信号_测试1：记录突破高点但不买入
    2. 使用二次突破信号_测试1：记录突破高点但不买入  
    3. 第三次创新高：以前两次突破高点的最高值买入（而非当天收盘价）
    4. 等待期间跌破动量止损则重置计数
    5. 每天计算保证盈利价格：第二天价格涨到多少时，卖出一半能让成本降到MA30*0.98
    6. 止损条件：收盘价低于动量止损（在未触发保证盈利前）
    7. 跟踪止盈：触发保证盈利后，收盘价低于MA30*0.98时清仓
    """
    import pandas as pd
    import numpy as np
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 计算测试版1信号
    from utils.technical_indicators import TechnicalIndicators
    data = TechnicalIndicators.calculate_startup_signal_test1(data)
    
    # 确保必要指标存在（使用测试版1信号）
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP', '首次突破信号_测试1', '二次突破信号_测试1']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        print(f"警告: 缺少必要指标 {missing_indicators}，无法执行第三次创新高-前高买入策略(测试版1-无回撤)")
        return None, None, None
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 初始化买入信号序列（不直接使用启动突破信号，手动处理）
    buy_signals = pd.Series(0, index=data.index)
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    executed_buy_signals = pd.Series(0, index=data.index)
    executed_sell_signals = pd.Series(0, index=data.index)
    
    # 交易记录
    trades = []
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    
    # 策略状态变量
    has_triggered_profit_guarantee = False  # 是否已触发保证盈利策略
    profit_guarantee_price = 0              # 保证盈利价格
    profit_guarantee_date = None            # 保证盈利触发日期
    max_gain_during_holding = 0.0           # 持仓期间最大浮盈
    max_loss_during_holding = 0.0           # 持仓期间最大浮亏
    max_price_during_holding = 0            # 持仓期间最高价
    min_price_during_holding = float('inf')  # 持仓期间最低价，初始化为无穷大
    
    # 第三次创新高策略专用状态变量（新策略增强版 - 使用测试1信号）
    breakthrough_count = 0                  # 突破次数计数器
    highest_price_record = 0                # 记录的总最高价（用于判断第三次创新高）
    first_breakthrough_high = 0             # 首次突破的高点
    second_breakthrough_high = 0            # 二次突破的高点
    waiting_for_third = False               # 是否在等待第三次创新高
    
    # 新增：记录交易过程的变量
    current_trade_stages = []  # 记录当前交易的各个阶段
    
    # 回测主循环
    for i, date in enumerate(data.index):
        if i == 0:
            positions[date] = 0
            cash[date] = initial_capital
            holdings[date] = 0
            portfolio_value[date] = initial_capital
            continue
        
        prev_date = data.index[i-1]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        current_open_price = data.loc[date, '开盘'] if '开盘' in data.columns else data.loc[date, '开盘价'] if '开盘价' in data.columns else current_price
        current_ma30 = data.loc[date, 'MA30']
        current_momentum_stop = data.loc[date, 'BREAKTHROUGH_MOMENTUM_STOP']
        
        # 记录第三次创新高策略每日状态(测试版1)
        if debugger and debugger.enable_debug:
            stock_data = data.loc[date].to_dict()
            stock_data['动量止损'] = current_momentum_stop
            stock_data['MA30'] = current_ma30
            
            # 构建状态描述(测试版1)
            status_info = []
            status_info.append(f"收盘:{current_price:.2f}")
            status_info.append(f"最高:{current_high_price:.2f}")
            status_info.append(f"开盘:{current_open_price:.2f}")
            status_info.append(f"动量止损:{current_momentum_stop:.2f}")
            status_info.append(f"MA30:{current_ma30:.2f}")
            status_info.append(f"首次突破信号_测试1:{data.loc[date, '首次突破信号_测试1']}")
            status_info.append(f"二次突破信号_测试1:{data.loc[date, '二次突破信号_测试1']}")
            
            if breakthrough_count > 0:
                status_info.append(f"首次高点:{first_breakthrough_high:.2f}")
            if breakthrough_count > 1:
                status_info.append(f"二次高点:{second_breakthrough_high:.2f}")
                status_info.append(f"历史最高:{highest_price_record:.2f}")
            
            operation = "(测试版1)"
            reason = " | ".join(status_info)
            if positions[prev_date] > 0:
                profit_pct = ((current_price / current_buy_price) - 1) * 100
                reason += f" | 买入成本:{current_buy_price:.2f} | 持仓盈亏:{profit_pct:.2f}%"
            
            debugger.record_third_high_status(
                date.strftime('%Y-%m-%d'), 
                stock_data,
                breakthrough_count,
                first_breakthrough_high,
                second_breakthrough_high,
                waiting_for_third,
                positions[prev_date],
                operation,
                reason
            )
        
        # 默认继承前一天状态
        positions[date] = positions[prev_date]
        cash[date] = cash[prev_date]
        current_position = positions[prev_date]
        
        # 如果有持仓，更新浮盈浮亏和价格跟踪
        if current_position > 0 and current_buy_price > 0:
            current_gain_pct = (current_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct)
            max_loss_during_holding = min(max_loss_during_holding, current_gain_pct)
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price)
            
            # 计算保证盈利价格：卖出一半后，剩余持仓成本等于MA30*0.98
            # 公式：P_tomorrow = 2 * P_cost - MA30*0.98
            if current_ma30 > 0:
                profit_guarantee_price = 2 * current_buy_price - current_ma30 * 0.98
                # 确保保证盈利价格不低于成本价
                profit_guarantee_price = max(profit_guarantee_price, current_buy_price * 1.01)
        
        # 检查卖出条件
        should_sell = False
        sell_reason = ""
        sell_ratio = 100.0  # 默认全部卖出
        
        if current_position > 0:
            # 1. 检查是否触发保证盈利策略
            if not has_triggered_profit_guarantee and current_high_price >= profit_guarantee_price:
                should_sell = True
                sell_ratio = 50.0  # 卖出一半
                sell_reason = f"触发保证盈利策略，最高价 {current_high_price:.2f} 达到目标 {profit_guarantee_price:.2f}，卖出50%"
                has_triggered_profit_guarantee = True
                profit_guarantee_date = date  # 记录保证盈利触发日期
                
                # 记录保证盈利阶段
                current_trade_stages.append({
                    'stage': '保证盈利触发',
                    'date': date,
                    'price': current_price,
                    'ratio': 50.0,
                    'reason': sell_reason
                })
                
                # 记录保证盈利触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'profit_guarantee_trigger', 
                        [{'condition': '保证盈利触发', 'high_price': current_high_price, 'target_price': profit_guarantee_price}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 保证盈利触发: 最高价={current_high_price:.2f}, 目标价={profit_guarantee_price:.2f}")
                
            # 2. 检查止损条件（仅在未触发保证盈利策略时）
            elif not has_triggered_profit_guarantee and current_price < current_momentum_stop:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"止损触发，收盘价 {current_price:.2f} 低于动量止损 {current_momentum_stop:.2f}"
                
                # 记录止损阶段
                current_trade_stages.append({
                    'stage': '止损',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录止损触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'stop_loss_trigger', 
                        [{'condition': '止损触发', 'close_price': current_price, 'momentum_stop': current_momentum_stop}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 止损触发: 收盘价={current_price:.2f}, 止损价={current_momentum_stop:.2f}")
                
            # 3. 检查跟踪止盈条件（仅在已触发保证盈利策略后）
            elif has_triggered_profit_guarantee and current_price < current_ma30 * 0.98:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"跟踪止盈触发，收盘价 {current_price:.2f} 低于MA30*0.98 {current_ma30 * 0.98:.2f}"
                
                # 记录跟踪止盈阶段
                current_trade_stages.append({
                    'stage': '跟踪止盈',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录跟踪止盈触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'trailing_stop_trigger', 
                        [{'condition': '跟踪止盈触发', 'close_price': current_price, 'ma30_threshold': current_ma30 * 0.98}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跟踪止盈触发: 收盘价={current_price:.2f}, MA30*0.98={current_ma30 * 0.98:.2f}")
        
        # 执行卖出
        if should_sell and current_position > 0:
            # 计算实际卖出股数
            shares_to_sell = int(current_position * (sell_ratio / 100.0))
            if shares_to_sell <= 0:
                shares_to_sell = 1
            elif shares_to_sell > current_position:
                shares_to_sell = current_position
            
            # 执行卖出交易
            sell_price_with_slippage = current_price * (1 - slippage)
            sell_value_amount = shares_to_sell * sell_price_with_slippage
            commission = sell_value_amount * commission_rate
            stamp_duty = sell_value_amount * stamp_duty_rate
            cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
            
            # 更新持仓
            remaining_position = current_position - shares_to_sell
            positions[date] = remaining_position
            
            # 如果完全清仓，生成完整交易记录
            if remaining_position == 0:
                # 计算交易指标 - 使用实际交易天数
                total_holding_days = 0
                profit_guarantee_days = 0
                
                if current_buy_date:
                    # 计算清仓的实际交易天数
                    buy_idx = data.index.get_loc(current_buy_date)
                    sell_idx = data.index.get_loc(date)
                    total_holding_days = sell_idx - buy_idx + 1  # 包含买入当天
                    
                    # 计算保盈天数的实际交易天数
                    if profit_guarantee_date:
                        profit_idx = data.index.get_loc(profit_guarantee_date)
                        profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
                
                trade_return_pct = ((current_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
                
                # 计算交易回撤
                trade_drawdown_pct = 0.0
                if max_price_during_holding > 0:
                    trade_drawdown_pct = ((max_price_during_holding - current_price) / max_price_during_holding) * 100
                
                # 计算最大本金亏损幅度
                max_capital_loss_pct = 0
                if current_buy_price > 0 and min_price_during_holding != float('inf'):
                    max_capital_loss_pct = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
                
                # 构建交易说明
                stage_descriptions = []
                for stage in current_trade_stages:
                    stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
                
                full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else sell_reason
                
                # 记录完整交易
                trades.append({
                    '买入日期': current_buy_date,
                    '卖出日期': date,
                    '买入价格': current_buy_price,
                    '卖出价格': current_price,
                    '保盈天数': profit_guarantee_days,
                    '清仓天数': total_holding_days,
                    '交易收益率(%)': trade_return_pct,
                    '最大浮盈(%)': max_gain_during_holding * 100,
                    '交易回撤(%)': trade_drawdown_pct,
                    '最大本金亏损幅度(%)': max_capital_loss_pct,
                    '卖出原因': full_sell_reason,
                    '卖出比例(%)': 100.0,  # 最终都是100%卖出
                    '保证盈利价格': profit_guarantee_price
                })
                
                # 重置所有状态
                current_position = 0
                current_buy_price = 0
                current_buy_date = None
                has_triggered_profit_guarantee = False
                profit_guarantee_price = 0
                profit_guarantee_date = None
                max_gain_during_holding = 0
                max_loss_during_holding = 0
                max_price_during_holding = 0
                min_price_during_holding = float('inf')
                current_trade_stages = []
                # 清仓时重置突破状态
                breakthrough_count = 0
                waiting_for_third = False
                highest_price_record = 0
                first_breakthrough_high = 0
                second_breakthrough_high = 0
                
            else:
                # 部分卖出后，更新成本价（如果是保证盈利策略触发的卖出）
                if "保证盈利策略" in sell_reason:
                    # 根据策略设计，剩余持仓的成本应该等于MA30*0.98
                    current_buy_price = current_ma30 * 0.98
                
                current_position = remaining_position
            
            executed_sell_signals[date] = 1
        
        # 第三次创新高-前高买入逻辑（核心修改 - 使用测试1信号）
        elif current_position == 0:
            # 检查市场和行业条件是否满足
            market_ok = True
            industry_ok = True
            
            # 如果有市场条件限制，则检查
            if market_conditions:
                market_ok = _check_market_conditions(market_data, date, market_conditions)
            
            # 如果有行业条件限制，则检查  
            if industry_conditions and stock_industry:
                industry_ok = _check_industry_conditions(market_data, date, stock_industry, industry_conditions)
            
            if not market_ok or not industry_ok:
                continue
            
            # 首次突破检测（使用测试1版本信号）
            if data.loc[date, '首次突破信号_测试1'] == 1 and breakthrough_count == 0:
                breakthrough_count = 1
                first_breakthrough_high = data.loc[date, '最高']  # 记录首次突破高点
                highest_price_record = first_breakthrough_high   # 更新总最高价记录
                waiting_for_third = True
                # 不买入，但继续执行资产计算
            
            # 二次突破检测（使用测试1版本信号）
            elif data.loc[date, '二次突破信号_测试1'] == 1 and breakthrough_count == 1:
                breakthrough_count = 2
                second_breakthrough_high = data.loc[date, '最高']  # 记录二次突破高点
                highest_price_record = max(highest_price_record, second_breakthrough_high)  # 更新总最高价记录
                # 不买入，但继续执行资产计算
            
            # 检查动量止损重置条件（适用于所有等待状态 - 修复BUG）
            if breakthrough_count > 0 and waiting_for_third and positions[prev_date] == 0:
                if data.loc[date, '收盘'] < current_momentum_stop:
                    # 跌破止损，重置计数
                    old_breakthrough_count = breakthrough_count
                    breakthrough_count = 0
                    waiting_for_third = False
                    highest_price_record = 0
                    first_breakthrough_high = 0
                    second_breakthrough_high = 0
                    
                    # 记录重置调试信息
                    if debugger and debugger.enable_debug:
                        stock_data = data.loc[date].to_dict()
                        debugger.record_signal_check(
                            date.strftime('%Y-%m-%d'), 'breakthrough_reset', 
                            [{'condition': '跌破动量止损', 'close_price': current_price, 'momentum_stop': current_momentum_stop, 'breakthrough_count_before': old_breakthrough_count}],
                            [True], 0, stock_data
                        )
                        print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跌破止损重置: 收盘={current_price:.2f}, 止损={current_momentum_stop:.2f}, 重置前突破计数={old_breakthrough_count}")
                    
                    # 在continue前执行资产计算（修复资产跳变问题）
                    holdings[date] = positions[date] * current_price
                    portfolio_value[date] = cash[date] + holdings[date]
                    continue
            
            # 等待第三次创新高（只有在没有被重置的情况下才检查）
            if breakthrough_count == 2 and waiting_for_third:
                # 检查是否创新高（必须超过之前记录的最高价）
                if data.loc[date, '最高'] > highest_price_record:
                    # 第三次创新高，执行买入
                    # 核心修改：使用前两次突破高点的最高值作为买入价格，但如果开盘价更高则用开盘价
                    target_buy_price = max(first_breakthrough_high, second_breakthrough_high)
                    
                    # 如果开盘价高于目标买入价格，说明跳空高开，使用开盘价买入
                    if current_open_price > target_buy_price:
                        buy_price = current_open_price
                    else:
                        buy_price = target_buy_price
                    
                    buy_price_with_slippage = buy_price * (1 + slippage)
                    max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
                    
                    if max_shares > 0:
                        buy_value_amount = max_shares * buy_price_with_slippage
                        commission = buy_value_amount * commission_rate
                        total_cost = buy_value_amount + commission
                        
                        if total_cost <= cash[prev_date]:
                            cash[date] = cash[prev_date] - total_cost
                            positions[date] = max_shares
                            current_position = max_shares
                            current_buy_price = buy_price  # 使用前两次突破高点作为成本价
                            current_buy_date = date
                            
                            # 重置状态变量
                            has_triggered_profit_guarantee = False
                            profit_guarantee_price = 0
                            profit_guarantee_date = None
                            max_gain_during_holding = 0
                            max_loss_during_holding = 0
                            max_price_during_holding = current_price
                            min_price_during_holding = current_price
                            current_trade_stages = []
                            
                            # 不在买入时重置突破计数，保持为2，与strategy_signals.py保持一致
                            
                            executed_buy_signals[date] = 1
                            
                            # 记录第三次创新高买入调试信息
                            if debugger and debugger.enable_debug:
                                stock_data = data.loc[date].to_dict()
                                debugger.record_third_high_buy_signal(
                                    date.strftime('%Y-%m-%d'),
                                    stock_data,
                                    data.loc[date, '最高'],
                                    target_buy_price,
                                    buy_price,
                                    max_shares
                                )
        
        # 在所有交易逻辑完成后，更新持仓市值和组合价值
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    # 如果最后仍有持仓，按最后价格平仓
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        # 模拟最后清仓
        final_value = current_position * final_price
        cash.iloc[-1] = cash.iloc[-1] + final_value
        positions.iloc[-1] = 0
        holdings.iloc[-1] = 0
        portfolio_value.iloc[-1] = cash.iloc[-1]
        
        # 添加最终清仓记录
        if current_buy_date:
            final_return_pct = ((final_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
            trades.append({
                '买入日期': current_buy_date,
                '卖出日期': final_date,
                '买入价格': current_buy_price,
                '卖出价格': final_price,
                '保盈天数': 0,
                '清仓天数': 0,
                '交易收益率(%)': final_return_pct,
                '最大浮盈(%)': max_gain_during_holding * 100,
                '交易回撤(%)': 0,
                '最大本金亏损幅度(%)': 0,
                '卖出原因': '期末强制清仓',
                '卖出比例(%)': 100.0,
                '保证盈利价格': profit_guarantee_price
            })
    
    # 构建回测结果
    results_df = pd.DataFrame({
        '收盘价': data['收盘'],
        '买入信号': executed_buy_signals,
        '卖出信号': executed_sell_signals,
        '持仓量': positions,
        '现金': cash,
        '组合价值': portfolio_value
    })
    
    # 计算统计指标
    final_portfolio = portfolio_value.iloc[-1]
    total_return = (final_portfolio / initial_capital) - 1
    
    # 计算年化收益率
    days_count = len(data)
    annual_return = (1 + total_return) ** (252 / days_count) - 1 if days_count > 0 else 0
    
    # 计算最大回撤
    running_max = portfolio_value.expanding().max()
    drawdowns = (portfolio_value - running_max) / running_max
    max_drawdown = abs(drawdowns.min()) if not drawdowns.empty else 0
    
    # 计算Sharpe比率
    daily_returns = portfolio_value.pct_change().dropna()
    if len(daily_returns) > 1 and daily_returns.std() != 0:
        sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252)
    else:
        sharpe_ratio = 0
    
    # 交易统计
    num_trades = len(trades)
    winning_trades = len([t for t in trades if t['交易收益率(%)'] > 0]) if trades else 0
    win_rate = winning_trades / num_trades if num_trades > 0 else 0
    
    # 平均盈利和亏损
    profitable_trades = [t['交易收益率(%)'] for t in trades if t['交易收益率(%)'] > 0]
    losing_trades = [t['交易收益率(%)'] for t in trades if t['交易收益率(%)'] <= 0]
    
    avg_profit = np.mean(profitable_trades) if profitable_trades else 0
    avg_loss = abs(np.mean(losing_trades)) if losing_trades else 0
    
    stats_dict = {
        '策略类型': '第三次创新高-前高买入策略(测试版1-无回撤)',
        '期末组合价值': f"{final_portfolio:.2f}",
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{avg_profit / avg_loss:.2f}" if avg_loss > 0 else "无亏损",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}"
    }
    
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    return results_df, stats_dict, trade_log_df


def _run_backtest_with_startup_ma30_test1_strategy(stock_code, data, start_date, end_date,
                                                   market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                                   slippage, stamp_duty_rate, buy_logic="OR", debugger=None):
    """
    启动突破+MA30策略测试版1，移除首次/二次突破中的回撤条件
    
    策略逻辑：
    1. 启动突破信号_测试1买入，记录成本价
    2. 每天计算保证盈利价格：第二天价格涨到多少时，卖出一半能让成本降到MA30*0.98
    3. 止损条件：收盘价低于动量止损（在未触发保证盈利前）
    4. 跟踪止盈：触发保证盈利后，收盘价低于MA30*0.98时清仓
    """
    import pandas as pd
    import numpy as np
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 计算测试版1信号
    from utils.technical_indicators import TechnicalIndicators
    data = TechnicalIndicators.calculate_startup_signal_test1(data)
    
    # 确保必要指标存在（包括启动突破信号_测试1）
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP', '启动突破信号_测试1']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        print(f"警告: 缺少必要指标 {missing_indicators}，无法执行启动突破+MA30策略(测试版1)")
        return None, None, None
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 生成启动突破信号_测试1的买入信号
    startup_buy_conditions = [{'indicator1': '启动突破信号_测试1', 'condition': '等于', 'value': 1, 'use_value': True}]
    buy_signals = _generate_signals_with_market_conditions(data, market_conditions, industry_conditions, startup_buy_conditions, buy_logic, market_data, stock_industry, debugger)
    
    # 使用启动突破+MA30策略的核心逻辑
    return _execute_startup_ma30_core_logic(stock_code, data, buy_signals, initial_capital, commission_rate, slippage, stamp_duty_rate)




def _execute_startup_ma30_core_logic(stock_code, data, buy_signals, initial_capital, commission_rate, slippage, stamp_duty_rate):
    """
    启动突破+MA30策略核心逻辑的通用实现
    """
    import pandas as pd
    import numpy as np
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    # 交易状态跟踪
    current_buy_price = 0
    current_buy_date = None
    profit_guarantee_price = 0
    profit_guarantee_triggered = False
    profit_guarantee_date = None
    max_price_during_holding = 0
    min_price_during_holding = float('inf')
    
    # 交易记录
    trades = []
    completed_trades = []  # 完整交易记录（买入+卖出配对）
    
    for i, date in enumerate(data.index):
        if i == 0:
            continue
            
        prev_date = data.index[i-1]
        current_position = positions[prev_date]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        cash[date] = cash[prev_date]
        
        # 买入逻辑
        if buy_signals[date] and current_position == 0:
            available_cash = cash[date]
            if available_cash > 0:
                buy_price_with_slippage = current_price * (1 + slippage)
                max_shares = int((available_cash * 0.98) / buy_price_with_slippage)
                
                if max_shares > 0:
                    buy_value_amount = max_shares * buy_price_with_slippage
                    commission = buy_value_amount * commission_rate
                    total_cost = buy_value_amount + commission
                    
                    if total_cost <= available_cash:
                        positions[date] = max_shares
                        cash[date] = available_cash - total_cost
                        current_buy_price = buy_price_with_slippage
                        current_buy_date = date
                        profit_guarantee_triggered = False
                        profit_guarantee_date = None
                        max_price_during_holding = current_price
                        min_price_during_holding = current_price
                        
                        trades.append({
                            '股票代码': stock_code,
                            '交易日期': date,
                            '交易类型': '买入',
                            '价格': buy_price_with_slippage,
                            '数量': max_shares,
                            '金额': buy_value_amount,
                            '手续费': commission,
                            '总成本': total_cost,
                            '策略类型': '启动突破+MA30策略'
                        })
                        continue
        
        # 更新持仓状态
        positions[date] = current_position
        
        # 如果有持仓，执行卖出逻辑
        if current_position > 0:
            # 更新持仓期间的最高价和最低价
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price)
            
            should_sell = False
            sell_ratio = 100
            sell_reason = ""
            
            # 计算当前MA30
            current_ma30 = data.loc[date, 'MA30']
            current_momentum_stop = data.loc[date, 'BREAKTHROUGH_MOMENTUM_STOP']
            
            # 计算保证盈利价格：卖出一半后，剩余持仓成本等于MA30*0.98
            if not profit_guarantee_triggered:
                # 公式：P_tomorrow = 2 * P_cost - MA30*0.98
                if current_ma30 > 0:
                    profit_guarantee_price = 2 * current_buy_price - current_ma30 * 0.98
                    # 确保保证盈利价格不低于成本价
                    profit_guarantee_price = max(profit_guarantee_price, current_buy_price * 1.01)
                else:
                    # 如果MA30无效，使用保守策略
                    profit_guarantee_price = current_buy_price * 1.02
                
                if current_high_price >= profit_guarantee_price:
                    # 触发保证盈利，卖出50%
                    profit_guarantee_triggered = True
                    profit_guarantee_date = date
                    should_sell = True
                    sell_ratio = 50
                    sell_reason = "触发保证盈利"
                elif current_price < current_momentum_stop:
                    # 未触发保证盈利前的止损
                    should_sell = True
                    sell_ratio = 100
                    sell_reason = "动量止损"
            else:
                # 已触发保证盈利，跟踪止盈
                if current_price < current_ma30 * 0.98:
                    should_sell = True
                    sell_ratio = 100
                    sell_reason = "跟踪止盈"
            
            # 执行卖出
            if should_sell and current_position > 0:
                shares_to_sell = int(current_position * (sell_ratio / 100.0))
                if shares_to_sell <= 0:
                    shares_to_sell = 1
                elif shares_to_sell > current_position:
                    shares_to_sell = current_position
                
                sell_price_with_slippage = current_price * (1 - slippage)
                sell_value_amount = shares_to_sell * sell_price_with_slippage
                commission = sell_value_amount * commission_rate
                stamp_duty = sell_value_amount * stamp_duty_rate
                cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
                
                remaining_position = current_position - shares_to_sell
                positions[date] = remaining_position
                
                # 计算这笔卖出的收益率
                net_sell_income = sell_value_amount - commission - stamp_duty
                
                # 找到对应的买入成本（按比例计算）
                if shares_to_sell == current_position:
                    # 全部卖出，使用全部成本
                    buy_cost_for_this_sell = current_buy_price * shares_to_sell
                else:
                    # 部分卖出，按比例计算成本
                    buy_cost_for_this_sell = current_buy_price * shares_to_sell
                
                # 计算交易收益率
                trade_return_pct = ((net_sell_income - buy_cost_for_this_sell) / buy_cost_for_this_sell) * 100 if buy_cost_for_this_sell > 0 else 0
                
                trades.append({
                    '股票代码': stock_code,
                    '交易日期': date,
                    '交易类型': f'卖出({sell_reason})',
                    '价格': sell_price_with_slippage,
                    '数量': shares_to_sell,
                    '金额': sell_value_amount,
                    '手续费': commission,
                    '印花税': stamp_duty,
                    '总收入': net_sell_income,
                    '策略类型': '启动突破+MA30策略'
                })
                
                # 计算持仓天数
                holding_days = (date - current_buy_date).days if current_buy_date else 0
                
                # 计算保盈天数（如果已触发保证盈利）
                profit_guarantee_days = 0
                if profit_guarantee_triggered and profit_guarantee_date:
                    profit_guarantee_days = (profit_guarantee_date - current_buy_date).days
                
                # 创建完整交易记录（包含界面需要的所有字段）
                completed_trades.append({
                    '股票代码': stock_code,
                    '买入日期': current_buy_date,
                    '卖出日期': date,
                    '保盈天数': profit_guarantee_days,
                    '清仓天数': holding_days,
                    '交易收益率(%)': trade_return_pct,
                    '最大浮盈(%)': ((max_price_during_holding - current_buy_price) / current_buy_price * 100) if max_price_during_holding > current_buy_price else 0,
                    '交易回撤(%)': ((max_price_during_holding - current_price) / max_price_during_holding * 100) if max_price_during_holding > 0 else 0,
                    '最大本金亏损幅度(%)': ((current_buy_price - min_price_during_holding) / current_buy_price * 100) if min_price_during_holding < current_buy_price else 0,
                    '卖出比例(%)': (shares_to_sell / current_position * 100) if current_position > 0 else 100,
                    '保证盈利价格': current_buy_price * 1.02,  # 保证盈利触发价格
                    '卖出原因': sell_reason,
                    # 保留用于汇总统计的字段
                    '买入价格': current_buy_price,
                    '卖出价格': sell_price_with_slippage,
                    '数量': shares_to_sell,
                    '买入成本': buy_cost_for_this_sell,
                    '卖出收入': net_sell_income,
                    '策略类型': '启动突破+MA30策略'
                })
                
                # 如果完全清仓，重置状态
                if remaining_position == 0:
                    current_buy_price = 0
                    current_buy_date = None
                    profit_guarantee_triggered = False
                    profit_guarantee_date = None
                    max_price_during_holding = 0
                    min_price_during_holding = float('inf')
        
        # 在所有交易逻辑完成后，更新持仓市值和组合价值
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    # 期末平仓处理 - 如果回测结束时还有持仓
    final_position = positions.iloc[-1] if len(positions) > 0 else 0
    if final_position > 0 and current_buy_date:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        # 计算期末持仓的交易数据
        holding_days = (final_date - current_buy_date).days if current_buy_date else 0
        
        # 计算期末收益率
        buy_cost_total = current_buy_price * final_position
        final_value = final_position * final_price
        trade_return_pct = ((final_value - buy_cost_total) / buy_cost_total) * 100 if buy_cost_total > 0 else 0
        
        # 计算保盈天数
        profit_guarantee_days = 0
        if profit_guarantee_triggered and profit_guarantee_date and current_buy_date:
            profit_guarantee_days = (profit_guarantee_date - current_buy_date).days
        
        # 添加期末平仓交易记录
        completed_trades.append({
            '股票代码': stock_code,
            '买入日期': current_buy_date,
            '卖出日期': final_date,
            '保盈天数': profit_guarantee_days,
            '清仓天数': holding_days,
            '交易收益率(%)': trade_return_pct,
            '最大浮盈(%)': ((max_price_during_holding - current_buy_price) / current_buy_price * 100) if max_price_during_holding > current_buy_price else 0,
            '交易回撤(%)': ((max_price_during_holding - final_price) / max_price_during_holding * 100) if max_price_during_holding > 0 else 0,
            '最大本金亏损幅度(%)': ((current_buy_price - min_price_during_holding) / current_buy_price * 100) if min_price_during_holding < current_buy_price else 0,
            '卖出比例(%)': 100.0,
            '保证盈利价格': current_buy_price * 1.02,
            '卖出原因': '期末平仓',
            # 保留用于汇总统计的字段
            '买入价格': current_buy_price,
            '卖出价格': final_price,
            '数量': final_position,
            '买入成本': buy_cost_total,
            '卖出收入': final_value,
            '策略类型': '启动突破+MA30策略'
        })
    
    # 计算回测结果
    results_df = pd.DataFrame({
        '日期': data.index,
        '收盘价': data['收盘'].values,
        '持仓数量': positions.values,
        '现金': cash.values,
        '持仓价值': holdings.values,
        '组合价值': portfolio_value.values,  # 修正列名为组合价值
        '买入信号': buy_signals.values
    })
    results_df.set_index('日期', inplace=True)
    
    # 计算完整的统计指标
    total_days = (data.index[-1] - data.index[0]).days
    total_years = total_days / 365.0
    
    total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
    annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 else 0
    
    # 计算最大回撤
    cumulative_max = portfolio_value.cummax()
    drawdown = (portfolio_value - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()
    
    # 计算夏普比率
    daily_returns = portfolio_value.pct_change().fillna(0)
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() != 0 else 0
    
    # 交易统计
    buy_trades = [t for t in trades if t['交易类型'] == '买入']
    sell_trades = [t for t in trades if '卖出' in t['交易类型']]
    
    num_trades = len(buy_trades)  # 以买入次数为准
    
    # 计算每笔交易的收益率（用于胜率计算）
    calculated_trades = []
    if len(buy_trades) > 0 and len(sell_trades) > 0:
        # 按买入顺序处理每笔交易
        used_sells = set()
        for buy_trade in buy_trades:
            # 找到这次买入后最近的一次卖出（且未被使用）
            matching_sells = [s for s in sell_trades 
                            if s['交易日期'] > buy_trade['交易日期'] 
                            and id(s) not in used_sells]
            if matching_sells:
                # 按日期排序，取最早的卖出
                sell_trade = min(matching_sells, key=lambda x: x['交易日期'])
                used_sells.add(id(sell_trade))
                
                # 计算这笔交易的收益
                buy_cost = buy_trade.get('总成本', 0)
                sell_income = sell_trade.get('总收入', 0)
                
                # 如果总收入是NaN，则用金额减去手续费和印花税
                if pd.isna(sell_income) or sell_income == 0:
                    sell_amount = sell_trade.get('金额', 0)
                    sell_commission = sell_trade.get('手续费', 0)
                    sell_stamp_duty = sell_trade.get('印花税', 0)
                    sell_income = sell_amount - sell_commission - sell_stamp_duty
                
                if buy_cost > 0 and sell_income > 0:
                    profit_rate = ((sell_income - buy_cost) / buy_cost) * 100
                    calculated_trades.append(profit_rate)
    
    # 基于完整交易记录计算胜率和盈亏统计
    if completed_trades and len(completed_trades) > 0:
        # 从完整交易记录中统计盈利交易
        profit_trades = [t for t in completed_trades if t.get('交易收益率(%)', 0) > 0]
        loss_trades = [t for t in completed_trades if t.get('交易收益率(%)', 0) <= 0]
        
        win_count = len(profit_trades)
        total_completed_trades = len(completed_trades)
        win_rate = win_count / total_completed_trades if total_completed_trades > 0 else 0
        
        # 计算平均盈利和亏损
        if profit_trades:
            avg_profit = sum(t['交易收益率(%)'] for t in profit_trades) / len(profit_trades)
        else:
            avg_profit = 0
            
        if loss_trades:
            avg_loss = abs(sum(t['交易收益率(%)'] for t in loss_trades) / len(loss_trades))
        else:
            avg_loss = 0
            
        profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
        
        # 使用完整交易数量作为实际交易次数（而不是买入次数）
        num_trades = total_completed_trades
        
    elif calculated_trades:
        # 备用方案：使用计算出的交易收益率
        win_count = sum(1 for rate in calculated_trades if rate > 0)
        loss_count = len(calculated_trades) - win_count
        win_rate = win_count / len(calculated_trades)
        
        winning_trades = [rate for rate in calculated_trades if rate > 0]
        losing_trades = [abs(rate) for rate in calculated_trades if rate < 0]
        
        avg_profit = sum(winning_trades) / len(winning_trades) if winning_trades else 0
        avg_loss = sum(losing_trades) / len(losing_trades) if losing_trades else 0
        profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
    else:
        # 默认值
        win_rate = 0
        avg_profit = 0
        avg_loss = 0
        profit_loss_ratio = 0
    
    # 计算盈利交易次数
    if completed_trades and len(completed_trades) > 0:
        win_count = len([t for t in completed_trades if t.get('交易收益率(%)', 0) > 0])
    elif calculated_trades:
        win_count = sum(1 for rate in calculated_trades if rate > 0)
    else:
        win_count = 0
    
    stats_dict = {
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '盈利交易': win_count,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{profit_loss_ratio:.2f}",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}"
    }
    
    # 使用完整交易记录作为trade_log_df，因为它包含交易收益率
    if completed_trades:
        try:
            trade_log_df = pd.DataFrame(completed_trades)
        except Exception as e:
            print(f"创建DataFrame时出错: {e}")
            print(f"completed_trades类型: {type(completed_trades)}")
            print(f"completed_trades长度: {len(completed_trades)}")
            if completed_trades:
                print(f"第一个记录类型: {type(completed_trades[0])}")
                print(f"第一个记录内容: {completed_trades[0]}")
            trade_log_df = pd.DataFrame()
    else:
        trade_log_df = pd.DataFrame()
    
    return results_df, stats_dict, trade_log_df








def _run_backtest_with_optimized_strategy(stock_code, data, start_date, end_date,
                                        market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                        slippage, stamp_duty_rate, buy_logic="OR"):
    """
    保证盈利策略的优化版本
    
    基础策略：保证盈利策略
    优化条件：买入后，当第一次出现AO指标连续2天下降时，如果ADX没有大于40，清仓
    注意：只针对买入后的第一次AO连续下降2天进行判断，后续都不用判断了
    
    策略逻辑：
    1. 33信号买入，记录成本价
    2. 每天计算保证盈利价格：第二天价格涨到多少时，卖出一半能让成本降到MA50*0.98
    3. 优化条件：买入后第一次AO连续2天下降且ADX<=40时清仓
    4. 止损条件：收盘价低于动量止损（在未触发保证盈利前）
    5. 跟踪止盈：触发保证盈利后，收盘价低于MA50*0.98时清仓
    """
    import pandas as pd
    import numpy as np
    
    # print(f"\n使用优化保证盈利策略回测: {stock_code}")  # 注释以提升性能
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 确保必要指标存在
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        # print(f"警告: 缺少必要指标 {missing_indicators}，无法执行优化策略")  # 注释以提升性能
        return None, None, None
    
    # 检查优化条件所需的AO和ADX指标
    optimization_indicators = ['AO', 'ADX']
    missing_opt_indicators = [ind for ind in optimization_indicators if ind not in data.columns]
    if missing_opt_indicators:
        # print(f"警告: 缺少优化指标 {missing_opt_indicators}，将不使用优化条件")  # 注释以提升性能
        use_optimization = False
    else:
        use_optimization = True
        # print("优化指标检查通过，将使用AO+ADX优化条件")  # 注释以提升性能
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 生成买入信号（包含总量和行业条件检查）
    buy_signals = _generate_signals_with_market_conditions(data, market_conditions, industry_conditions, buy_conditions, buy_logic, market_data, stock_industry, debugger)
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    executed_buy_signals = pd.Series(0, index=data.index)
    executed_sell_signals = pd.Series(0, index=data.index)
    
    # 交易记录
    trades = []
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    
    # 策略状态变量
    has_triggered_profit_guarantee = False  # 是否已触发保证盈利策略
    profit_guarantee_price = 0              # 保证盈利价格
    profit_guarantee_date = None            # 保证盈利触发日期
    max_gain_during_holding = 0.0           # 持仓期间最大浮盈
    max_loss_during_holding = 0.0           # 持仓期间最大浮亏
    max_price_during_holding = 0            # 持仓期间最高价
    min_price_during_holding = float('inf')  # 持仓期间最低价，初始化为无穷大
    
    # 优化条件状态变量
    ao_decline_checked = False              # 是否已经检查过第一次AO连续下降
    ao_decline_days = 0                     # 当前AO连续下降天数
    prev_ao_value = None                    # 前一天的AO值
    
    # 新增：记录交易过程的变量
    current_trade_stages = []  # 记录当前交易的各个阶段
    
    # print(f"数据范围: {data.index[0]} 到 {data.index[-1]}")  # 注释以提升性能
    
    # 回测主循环
    for i, date in enumerate(data.index):
        if i == 0:
            positions[date] = 0
            cash[date] = initial_capital
            holdings[date] = 0
            portfolio_value[date] = initial_capital
            continue
        
        prev_date = data.index[i-1]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        current_ma30 = data.loc[date, 'MA30']
        current_ma50 = data.loc[date, 'MA50'] if 'MA50' in data.columns else data.loc[date, 'MA30']  # 兼容性处理
        current_momentum_stop = data.loc[date, 'BREAKTHROUGH_MOMENTUM_STOP']
        
        # 获取优化指标值
        current_ao = data.loc[date, 'AO'] if use_optimization else None
        current_adx = data.loc[date, 'ADX'] if use_optimization else None
        
        # 【修复】重置每日的卖出变量，避免使用前一天的错误信息
        should_sell = False
        sell_reason = ""
        sell_ratio = 100.0
        
        # 默认继承前一天状态
        positions[date] = positions[prev_date]
        cash[date] = cash[prev_date]
        current_position = positions[prev_date]
        
        # 如果有持仓，更新浮盈浮亏和价格跟踪
        if current_position > 0 and current_buy_price > 0:
            current_gain_pct = (current_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct)
            max_loss_during_holding = min(max_loss_during_holding, current_gain_pct)
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price)
            
            # 计算保证盈利价格：卖出一半后，剩余持仓成本等于MA50*0.98
            # 公式：P_tomorrow = 2 * P_cost - MA50*0.98
            if current_ma50 > 0:
                profit_guarantee_price = 2 * current_buy_price - current_ma50 * 0.98
                # 确保保证盈利价格不低于成本价
                profit_guarantee_price = max(profit_guarantee_price, current_buy_price * 1.01)
            
            # 优化条件：检查AO连续下降情况（只在第一次检查）
            if use_optimization and not ao_decline_checked:
                if prev_ao_value is not None and current_ao is not None:
                    if current_ao < prev_ao_value:  # AO下降
                        ao_decline_days += 1
                        # print(f"  {date}: AO下降 (第{ao_decline_days}天), AO: {prev_ao_value:.4f} -> {current_ao:.4f}")  # 注释以提升性能
                        
                        # 关键修改：只在刚好达到连续2天下行时检查ADX
                        if ao_decline_days == 2:
                            # print(f"  {date}: 第一次AO连续2天下行触发，检查ADX条件")  # 注释以提升性能
                            ao_decline_checked = True  # 标记已检查，后续不再触发
                            
                            if current_adx is not None and current_adx <= 40:
                                should_sell = True
                                sell_ratio = 100.0
                                sell_reason = f"优化条件触发: AO连续2天下降且ADX({current_adx:.2f})<=40"
                                
                                # 记录优化条件阶段
                                current_trade_stages.append({
                                    'stage': 'AO+ADX优化',
                                    'date': date,
                                    'price': current_price,
                                    'ratio': 100.0,
                                    'reason': sell_reason
                                })
                                # print(f"  {date}: 优化条件满足，立即卖出")  # 注释以提升性能
                            # else:
                                # print(f"  {date}: ADX({current_adx})>40，优化条件不满足，继续持有（后续不再检查）")  # 注释以提升性能
                                
                    else:  # AO不再下降，重置计数
                        if ao_decline_days > 0:
                            # print(f"  {date}: AO不再下降，重置计数 (之前连续{ao_decline_days}天)")  # 注释以提升性能
                            pass
                        ao_decline_days = 0
                
                # 更新前一天的AO值
                prev_ao_value = current_ao
        
        # 检查卖出条件（不重复定义变量）
        if current_position > 0:
            # 1. 检查是否触发保证盈利策略（优化条件已在AO监控中处理）
            if not should_sell and not has_triggered_profit_guarantee and current_high_price >= profit_guarantee_price:
                should_sell = True
                sell_ratio = 50.0  # 卖出一半
                sell_reason = f"触发保证盈利策略，最高价 {current_high_price:.2f} 达到目标 {profit_guarantee_price:.2f}，卖出50%"
                has_triggered_profit_guarantee = True
                profit_guarantee_date = date  # 记录保证盈利触发日期
                
                # 记录保证盈利阶段
                current_trade_stages.append({
                    'stage': '保证盈利触发',
                    'date': date,
                    'price': current_price,
                    'ratio': 50.0,
                    'reason': sell_reason
                })
                
                # 记录保证盈利触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'profit_guarantee_trigger', 
                        [{'condition': '保证盈利触发', 'high_price': current_high_price, 'target_price': profit_guarantee_price}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 保证盈利触发: 最高价={current_high_price:.2f}, 目标价={profit_guarantee_price:.2f}")
                
            # 3. 检查止损条件（仅在未触发保证盈利策略且未触发优化条件时）
            elif not should_sell and not has_triggered_profit_guarantee and current_price < current_momentum_stop:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"止损触发，收盘价 {current_price:.2f} 低于动量止损 {current_momentum_stop:.2f}"
                
                # print(f"止损触发: {date}, 收盘价={current_price:.2f}, 动量止损={current_momentum_stop:.2f}")  # 注释以提升性能
                
                # 记录止损阶段
                current_trade_stages.append({
                    'stage': '止损',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录止损触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'stop_loss_trigger', 
                        [{'condition': '止损触发', 'close_price': current_price, 'momentum_stop': current_momentum_stop}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 止损触发: 收盘价={current_price:.2f}, 止损价={current_momentum_stop:.2f}")
                
            # 4. 检查跟踪止盈条件（仅在已触发保证盈利策略且未触发其他条件时）
            elif not should_sell and has_triggered_profit_guarantee and current_price < current_ma50 * 0.98:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"跟踪止盈触发，收盘价 {current_price:.2f} 低于MA50*0.98 {current_ma50 * 0.98:.2f}"
                
                # 记录跟踪止盈阶段
                current_trade_stages.append({
                    'stage': '跟踪止盈',
                    'date': date,
                    'price': current_price,
                    'ratio': 100.0,
                    'reason': sell_reason
                })
                
                # 记录跟踪止盈触发调试信息
                if debugger and debugger.enable_debug:
                    stock_data = data.loc[date].to_dict()
                    debugger.record_signal_check(
                        date.strftime('%Y-%m-%d'), 'trailing_stop_trigger', 
                        [{'condition': '跟踪止盈触发', 'close_price': current_price, 'ma30_threshold': current_ma30 * 0.98}],
                        [True], 1, stock_data
                    )
                    print(f"[DEBUG] {date.strftime('%Y-%m-%d')} 跟踪止盈触发: 收盘价={current_price:.2f}, MA30*0.98={current_ma30 * 0.98:.2f}")
        
        # 执行卖出
        if should_sell and current_position > 0:
            # 计算实际卖出股数
            shares_to_sell = int(current_position * (sell_ratio / 100.0))
            if shares_to_sell <= 0:
                shares_to_sell = 1
            elif shares_to_sell > current_position:
                shares_to_sell = current_position
            
            # 执行卖出交易
            sell_price_with_slippage = current_price * (1 - slippage)
            sell_value_amount = shares_to_sell * sell_price_with_slippage
            commission = sell_value_amount * commission_rate
            stamp_duty = sell_value_amount * stamp_duty_rate
            cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
            
            # 更新持仓
            remaining_position = current_position - shares_to_sell
            positions[date] = remaining_position
            
            # 如果完全清仓，生成完整交易记录
            if remaining_position == 0:
                # 计算交易指标 - 使用实际交易天数
                total_holding_days = 0
                profit_guarantee_days = 0
                
                if current_buy_date:
                    # 计算清仓的实际交易天数
                    buy_idx = data.index.get_loc(current_buy_date)
                    sell_idx = data.index.get_loc(date)
                    total_holding_days = sell_idx - buy_idx + 1  # 包含买入当天
                    
                    # 计算保盈天数的实际交易天数
                    if profit_guarantee_date:
                        profit_idx = data.index.get_loc(profit_guarantee_date)
                        profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
                
                trade_return_pct = ((current_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
                
                # 计算交易回撤
                trade_drawdown_pct = 0.0
                if max_price_during_holding > 0:
                    trade_drawdown_pct = ((max_price_during_holding - current_price) / max_price_during_holding) * 100
                
                # 计算最大本金亏损幅度
                max_capital_loss_pct = 0
                if current_buy_price > 0 and min_price_during_holding != float('inf'):
                    max_capital_loss_pct = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
                
                # 构建交易说明
                stage_descriptions = []
                for stage in current_trade_stages:
                    stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
                
                full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else sell_reason
                
                # 记录完整交易
                trades.append({
                    '买入日期': current_buy_date,
                    '卖出日期': date,
                    '买入价格': current_buy_price,
                    '卖出价格': current_price,
                    '保盈天数': profit_guarantee_days,
                    '清仓天数': total_holding_days,
                    '交易收益率(%)': trade_return_pct,
                    '最大浮盈(%)': max_gain_during_holding * 100,
                    '交易回撤(%)': trade_drawdown_pct,
                    '最大本金亏损幅度(%)': max_capital_loss_pct,
                    '卖出原因': full_sell_reason,
                    '卖出比例(%)': 100.0,  # 最终都是100%卖出
                    '保证盈利价格': profit_guarantee_price
                })
                
                # print(f"完整交易记录: {current_buy_date} → {date}")  # 注释以提升性能
                # print(f"  买入价: {current_buy_price:.2f}, 卖出价: {current_price:.2f}")  # 注释以提升性能
                # print(f"  交易收益: {trade_return_pct:.2f}%, 最大浮盈: {max_gain_during_holding*100:.2f}%")  # 注释以提升性能
                # print(f"  交易过程: {full_sell_reason}")  # 注释以提升性能
                
                # 重置所有状态
                current_position = 0
                current_buy_price = 0
                current_buy_date = None
                has_triggered_profit_guarantee = False
                profit_guarantee_price = 0
                profit_guarantee_date = None
                max_gain_during_holding = 0
                max_loss_during_holding = 0
                max_price_during_holding = 0
                min_price_during_holding = float('inf')
                current_trade_stages = []
                # 重置优化条件状态
                ao_decline_checked = False
                ao_decline_days = 0
                prev_ao_value = None
                
            else:
                # 部分卖出后，更新成本价（如果是保证盈利策略触发的卖出）
                if "保证盈利策略" in sell_reason:
                    # 根据策略设计，剩余持仓的成本应该等于MA50*0.98
                    current_buy_price = current_ma50 * 0.98
                    # print(f"保证盈利策略执行后，剩余持仓成本价调整为: {current_buy_price:.2f} (MA50*0.98)")  # 注释以提升性能
                
                current_position = remaining_position
            
            executed_sell_signals[date] = 1
            
            # print(f"卖出执行: {date}, 价格: {current_price:.2f}, 比例: {sell_ratio:.1f}%, 原因: {sell_reason}")  # 注释以提升性能
        
        # 执行买入（只在没有持仓且有买入信号时）
        elif current_position == 0 and buy_signals[date] == 1:
            buy_price_with_slippage = current_price * (1 + slippage)
            max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
            
            if max_shares > 0:
                buy_value_amount = max_shares * buy_price_with_slippage
                commission = buy_value_amount * commission_rate
                total_cost = buy_value_amount + commission
                
                if total_cost <= cash[prev_date]:
                    cash[date] = cash[prev_date] - total_cost
                    positions[date] = max_shares
                    current_position = max_shares
                    current_buy_price = current_price
                    current_buy_date = date
                    
                    # 重置状态变量
                    has_triggered_profit_guarantee = False
                    profit_guarantee_price = 0
                    profit_guarantee_date = None
                    max_gain_during_holding = 0
                    max_loss_during_holding = 0
                    max_price_during_holding = current_price
                    min_price_during_holding = current_price
                    current_trade_stages = []
                    # 重置优化条件状态
                    ao_decline_checked = False
                    ao_decline_days = 0
                    prev_ao_value = current_ao if use_optimization else None
                    
                    executed_buy_signals[date] = 1
                    
                    # print(f"买入执行: {date}, 价格: {current_price:.2f}, 数量: {max_shares}")  # 注释以提升性能
                    # if use_optimization:
                        # print(f"  初始AO值: {current_ao:.4f}, ADX值: {current_adx:.2f}")  # 注释以提升性能
        
        # 更新持仓市值和组合价值
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    # 如果最后仍有持仓，按最后价格平仓
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        # 计算实际交易天数
        holding_days = 0
        if current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            final_idx = data.index.get_loc(final_date)
            holding_days = final_idx - buy_idx + 1  # 包含买入当天
        
        trade_return_pct = ((final_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
        
        # 确保最后一天的浮盈也被记录
        if current_buy_price > 0:
            final_gain_pct = (final_price / current_buy_price) - 1
            max_gain_during_holding = max(max_gain_during_holding, final_gain_pct)
            max_price_during_holding = max(max_price_during_holding, final_price)
            min_price_during_holding = min(min_price_during_holding, final_price)
        
        # 计算期末交易回撤和最大本金亏损
        trade_drawdown_pct = 0.0
        if max_price_during_holding > 0:
            trade_drawdown_pct = ((max_price_during_holding - final_price) / max_price_during_holding) * 100
        
        max_capital_loss_pct_final = 0
        if current_buy_price > 0 and min_price_during_holding != float('inf'):
            max_capital_loss_pct_final = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)
        
        # 记录期末平仓阶段
        current_trade_stages.append({
            'stage': '期末平仓',
            'date': final_date,
            'price': final_price,
            'ratio': 100.0,
            'reason': '期末平仓'
        })
        
        # 构建完整交易说明
        stage_descriptions = []
        for stage in current_trade_stages:
            stage_descriptions.append(f"{stage['stage']}({stage['date'].strftime('%Y-%m-%d')}, {stage['price']:.2f}, {stage['ratio']:.0f}%)")
        
        full_sell_reason = " → ".join(stage_descriptions) if stage_descriptions else '期末平仓'
        
        # 计算保盈天数的实际交易天数
        final_profit_guarantee_days = 0
        if profit_guarantee_date and current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            profit_idx = data.index.get_loc(profit_guarantee_date)
            final_profit_guarantee_days = profit_idx - buy_idx + 1  # 包含买入当天
        
        trades.append({
            '买入日期': current_buy_date,
            '卖出日期': final_date,
            '买入价格': current_buy_price,
            '卖出价格': final_price,
            '保盈天数': final_profit_guarantee_days,
            '清仓天数': holding_days,
            '交易收益率(%)': trade_return_pct,
            '最大浮盈(%)': max_gain_during_holding * 100,
            '交易回撤(%)': trade_drawdown_pct,
            '最大本金亏损幅度(%)': max_capital_loss_pct_final,
            '卖出原因': full_sell_reason,
            '卖出比例(%)': 100.0,
            '保证盈利价格': profit_guarantee_price
        })
    
    # 计算统计指标
    total_days = (data.index[-1] - data.index[0]).days
    total_years = total_days / 365.0
    
    total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
    annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 else 0
    
    cumulative_max = portfolio_value.cummax()
    drawdown = (portfolio_value - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()
    
    daily_returns = portfolio_value.pct_change().fillna(0)
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() != 0 else 0
    
    # 交易统计
    num_trades = len(trades)
    win_count = sum(1 for trade in trades if trade['交易收益率(%)'] > 0)
    loss_count = num_trades - win_count
    
    win_rate = win_count / num_trades if num_trades > 0 else 0
    
    total_profit = sum(trade['交易收益率(%)'] for trade in trades if trade['交易收益率(%)'] > 0)
    total_loss = sum(abs(trade['交易收益率(%)']) for trade in trades if trade['交易收益率(%)'] < 0)
    
    avg_profit = total_profit / win_count if win_count > 0 else 0
    avg_loss = total_loss / loss_count if loss_count > 0 else 0
    profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
    
    # 统计优化条件的使用情况
    optimization_triggered_count = sum(1 for trade in trades if 'AO+ADX优化' in trade['卖出原因'])
    
    # 创建结果
    results_df = pd.DataFrame({
        '收盘价': data['收盘'],
        '买入信号': executed_buy_signals,
        '卖出信号': executed_sell_signals,
        '持仓量': positions,
        '现金': cash,
        '组合价值': portfolio_value
    })
    
    stats_dict = {
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{profit_loss_ratio:.2f}",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}",
        '优化条件触发次数': optimization_triggered_count
    }
    
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    # 打印优化策略总结 (已注释以提升性能)
    # print(f"\n=== 优化策略总结 ===")
    # print(f"是否使用优化条件: {'是' if use_optimization else '否'}")
    # if use_optimization:
    #     print(f"优化条件触发次数: {optimization_triggered_count}/{num_trades}")
    # print(f"交易统计: 总数{num_trades}, 胜率{win_rate:.2%}, 平均盈利{avg_profit:.2f}%, 平均亏损{avg_loss:.2f}%")
    
    return results_df, stats_dict, trade_log_df


def _run_backtest_with_floating_pnl(stock_code, data, start_date, end_date,
                                   market_conditions, industry_conditions, buy_conditions, stop_loss_conditions, take_profit_conditions,
                                   initial_capital, commission_rate, slippage, stamp_duty_rate,
                                   buy_logic="OR", stop_loss_logic="OR", take_profit_logic="OR", debugger=None):
    """
    支持浮盈浮亏条件的自定义回测函数
    
    Args:
        buy_logic: 买入条件的逻辑操作符 ("OR" 或 "AND")
        stop_loss_logic: 止损条件的逻辑操作符 ("OR" 或 "AND")
        take_profit_logic: 止盈条件的逻辑操作符 ("OR" 或 "AND")
        stop_loss_conditions: 止损条件列表
        take_profit_conditions: 止盈条件列表
    """
    import pandas as pd
    import numpy as np
    
    print(f"\n使用浮盈浮亏回测逻辑: {stock_code}")
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return None, None, None
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        print("警告: 数据中没有'收盘'或'收盘价'列")
        return None, None, None
    
    # 加载市场结构数据
    market_data = _load_market_structure_data()
    
    # 获取股票行业信息
    stock_industry = _get_stock_industry(stock_code)
    
    # 生成买入信号（包含总量和行业条件检查）
    buy_signals = _generate_signals_with_market_conditions(data, market_conditions, industry_conditions, buy_conditions, buy_logic, market_data, stock_industry, debugger)
    
    # 分离止损条件中的普通技术指标条件和浮盈浮亏条件
    normal_stop_loss_conditions = []
    floating_stop_loss_conditions = []
    max_gain_stop_loss_conditions = [] # 最大浮盈止损条件
    max_loss_stop_loss_conditions = [] # 新增：最大浮亏止损条件
    
    for condition in stop_loss_conditions:
        if condition.get('indicator1') == '最大浮盈':
            max_gain_stop_loss_conditions.append(condition)
        elif condition.get('indicator1') == '最大浮亏':
            max_loss_stop_loss_conditions.append(condition)
        elif condition.get('indicator1') in ['浮亏超过'] or condition.get('condition') == '百分比条件':
            floating_stop_loss_conditions.append(condition)
        else:
            normal_stop_loss_conditions.append(condition)
    
    # 分离止盈条件中的普通技术指标条件和浮盈浮亏条件
    normal_take_profit_conditions = []
    floating_take_profit_conditions = []
    max_gain_take_profit_conditions = [] # 最大浮盈止盈条件
    max_loss_take_profit_conditions = [] # 新增：最大浮亏止盈条件
    
    for condition in take_profit_conditions:
        if condition.get('indicator1') == '最大浮盈':
            max_gain_take_profit_conditions.append(condition)
        elif condition.get('indicator1') == '最大浮亏':
            max_loss_take_profit_conditions.append(condition)
        elif condition.get('indicator1') in ['浮盈超过'] or condition.get('condition') == '百分比条件':
            floating_take_profit_conditions.append(condition)
        else:
            normal_take_profit_conditions.append(condition)
    
    # 生成普通止损信号
    normal_stop_loss_signals = _generate_signals(data, normal_stop_loss_conditions, stop_loss_logic) if normal_stop_loss_conditions else pd.Series(0, index=data.index)
    
    # 生成普通止盈信号
    normal_take_profit_signals = _generate_signals(data, normal_take_profit_conditions, take_profit_logic) if normal_take_profit_conditions else pd.Series(0, index=data.index)
    
    # 调试打印：显示条件分类结果
    # print(f"  条件分类 - 普通止损: {len(normal_stop_loss_conditions)}, 浮亏止损: {len(floating_stop_loss_conditions)}, 最大浮盈止损: {len(max_gain_stop_loss_conditions)}")
    # print(f"  条件分类 - 普通止盈: {len(normal_take_profit_conditions)}, 浮盈止盈: {len(floating_take_profit_conditions)}, 最大浮盈止盈: {len(max_gain_take_profit_conditions)}")
    # if max_gain_take_profit_conditions:
    #     for i, condition in enumerate(max_gain_take_profit_conditions):
    #         print(f"    最大浮盈止盈条件{i+1}: indicator1={condition.get('indicator1')}, value={condition.get('value')}")
    
    # 初始化回测状态
    positions = pd.Series(0, index=data.index)
    cash = pd.Series(initial_capital, index=data.index)
    holdings = pd.Series(0.0, index=data.index)
    portfolio_value = pd.Series(initial_capital, index=data.index)
    
    executed_buy_signals = pd.Series(0, index=data.index)
    executed_sell_signals = pd.Series(0, index=data.index)
    
    # 交易记录
    trades = []
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    # 跟踪持仓期间的最大浮盈、最大浮亏和价格变化
    max_gain_during_holding = 0.0  # 持仓期间的最大浮盈百分比 (小数形式，如0.2代表20%)
    max_loss_during_holding = 0.0  # 新增：持仓期间的最大浮亏百分比 (小数形式，如-0.1代表-10%)
    max_price_during_holding = 0  # 持仓期间的最高价格
    min_price_during_holding = float('inf') # 持仓期间的最低价格，用于计算最大本金亏损
    
    # 回测逻辑
    for i, date in enumerate(data.index):
        if i == 0:
            positions[date] = 0
            cash[date] = initial_capital
            holdings[date] = 0
            portfolio_value[date] = initial_capital
            continue
        
        prev_date = data.index[i-1]
        current_price = data.loc[date, '收盘']
        current_high_price = data.loc[date, '最高'] if '最高' in data.columns else data.loc[date, '最高价'] if '最高价' in data.columns else current_price
        
        # 默认继承前一天状态
        positions[date] = positions[prev_date]
        cash[date] = cash[prev_date]
        current_position = positions[prev_date]
        
        # 如果有持仓，更新最大浮盈、最大浮亏和价格
        if current_position > 0 and current_buy_price > 0:
            current_gain_pct = (current_price / current_buy_price) - 1 # 当前浮盈浮亏百分比 (小数形式)
            prev_max_gain = max_gain_during_holding # 记录更新前的值
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct) # 更新最大浮盈
            max_loss_during_holding = min(max_loss_during_holding, current_gain_pct) # 更新最大浮亏 (取最小值，因为亏损是负数)
            max_price_during_holding = max(max_price_during_holding, current_price)
            min_price_during_holding = min(min_price_during_holding, current_price) # 更新持仓期间最低价
            
            # 调试打印：显示每日的浮盈变化（可选，用于调试）
            # if abs(max_gain_during_holding - prev_max_gain) > 0.001:  # 只在最大浮盈有显著变化时打印
            #     print(f"  {date.strftime('%Y-%m-%d')}: 当前浮盈 {current_gain_pct*100:.2f}%, 最大浮盈更新为 {max_gain_during_holding*100:.2f}%, 最大浮亏: {max_loss_during_holding*100:.2f}%")
        
        # 检查卖出条件 (需要在有持仓时才检查)
        should_sell = False
        sell_reason = ""
        
        if current_position > 0:
            # 分别检查止损和止盈条件
            
            # 1. 检查止损条件
            stop_loss_triggered = False
            stop_loss_reasons = []
            
            # 检查普通技术指标止损条件
            if normal_stop_loss_signals[date] == 1:
                stop_loss_triggered = True
                stop_loss_reasons.append("技术指标止损")
            
            # 检查浮亏止损条件
            if current_buy_price > 0:
                current_pnl_pct = (current_price / current_buy_price) - 1
                
                floating_stop_loss_results = []
                for condition in floating_stop_loss_conditions:
                    condition_type = condition.get('indicator1')
                    threshold_pct = condition.get('value', 0) / 100.0
                    
                    if condition_type == '浮亏超过' and current_pnl_pct <= -threshold_pct:
                        floating_stop_loss_results.append(True)
                        stop_loss_reasons.append(f"浮亏超过{threshold_pct*100:.1f}%")
                    else:
                        floating_stop_loss_results.append(False)
                
                # 如果有浮亏条件，根据止损逻辑判断
                if floating_stop_loss_results:
                    if stop_loss_logic.upper() == "AND":
                        floating_stop_loss_triggered = all(floating_stop_loss_results)
                    else:  # OR逻辑
                        floating_stop_loss_triggered = any(floating_stop_loss_results)
                    
                    if floating_stop_loss_triggered:
                        stop_loss_triggered = True

            # 检查最大浮盈止损条件 (确保利润型止损)
            if max_gain_stop_loss_conditions and current_buy_price > 0:
                max_gain_stop_loss_results = []
                for condition in max_gain_stop_loss_conditions:
                    threshold_value = condition.get('value', 0) # 直接使用数值，不除以100
                    condition_type = condition.get('condition', '')
                    # max_gain_during_holding 转换为百分比形式进行比较
                    max_gain_pct = max_gain_during_holding * 100
                    
                    result = False
                    if condition_type == "大于":
                        result = max_gain_pct > threshold_value
                    elif condition_type == "大于等于":
                        result = max_gain_pct >= threshold_value
                    elif condition_type == "小于":
                        result = max_gain_pct < threshold_value
                    elif condition_type == "小于等于":
                        result = max_gain_pct <= threshold_value
                    elif condition_type == "等于":
                        result = abs(max_gain_pct - threshold_value) < 0.01
                    
                    if result:
                        max_gain_stop_loss_results.append(True)
                        stop_loss_reasons.append(f"最大浮盈{max_gain_pct:.1f}% {condition_type} {threshold_value}% (止损触发)")
                    else:
                        max_gain_stop_loss_results.append(False)
                
                if max_gain_stop_loss_results:
                    max_gain_sl_triggered_by_this_type = any(max_gain_stop_loss_results)
                    if max_gain_sl_triggered_by_this_type:
                        stop_loss_triggered = True

            # 新增：检查最大浮亏止损条件
            if max_loss_stop_loss_conditions and current_buy_price > 0:
                max_loss_stop_loss_results = []
                for condition in max_loss_stop_loss_conditions:
                    threshold_value = condition.get('value', 0) # 直接使用数值
                    condition_type = condition.get('condition', '')
                    sell_ratio = condition.get('sell_ratio', 100) # 获取卖出比例
                    # max_loss_during_holding 转换为百分比形式进行比较 (注意：这是负数或0)
                    max_loss_pct = max_loss_during_holding * 100
                    
                    result = False
                    if condition_type == "大于":
                        result = max_loss_pct > threshold_value
                    elif condition_type == "大于等于":
                        result = max_loss_pct >= threshold_value
                    elif condition_type == "小于":
                        result = max_loss_pct < threshold_value
                    elif condition_type == "小于等于":
                        result = max_loss_pct <= threshold_value
                    elif condition_type == "等于":
                        result = abs(max_loss_pct - threshold_value) < 0.01
                    
                    if result:
                        max_loss_stop_loss_results.append(True)
                        stop_loss_reasons.append(f"最大浮亏{max_loss_pct:.1f}% {condition_type} {threshold_value}% (止损触发，卖出{sell_ratio}%)")
                    else:
                        max_loss_stop_loss_results.append(False)
                
                if max_loss_stop_loss_results:
                    max_loss_sl_triggered_by_this_type = any(max_loss_stop_loss_results)
                    if max_loss_sl_triggered_by_this_type:
                        stop_loss_triggered = True
            
            # 2. 检查止盈条件
            take_profit_triggered = False
            take_profit_reasons = []
            
            # 检查普通技术指标止盈条件
            normal_take_profit_triggered = normal_take_profit_signals[date] == 1
            
            # 检查浮盈止盈条件
            floating_take_profit_triggered = False
            if current_buy_price > 0:
                current_pnl_pct = (current_price / current_buy_price) - 1
                
                floating_take_profit_results = []
                for condition in floating_take_profit_conditions: # 只处理 '浮盈超过'
                    condition_type = condition.get('indicator1')
                    threshold_pct = condition.get('value', 0) / 100.0
                    
                    if condition_type == '浮盈超过' and current_pnl_pct >= threshold_pct:
                        floating_take_profit_results.append(True)
                        take_profit_reasons.append(f"浮盈超过{threshold_pct*100:.1f}%")
                    else:
                        floating_take_profit_results.append(False)
                
                # 如果有浮盈条件，根据止盈逻辑判断
                if floating_take_profit_results:
                    if take_profit_logic.upper() == "AND":
                        # AND 逻辑：所有"浮盈超过"条件都要满足 (虽然通常只有一个这类条件)
                        current_floating_tp_triggered = all(floating_take_profit_results)
                    else:  # OR逻辑
                        current_floating_tp_triggered = any(floating_take_profit_results)
                    if current_floating_tp_triggered:
                        floating_take_profit_triggered = True # 标记基于当前浮盈的止盈被触发

            # 检查最大浮盈止盈条件
            max_gain_take_profit_triggered = False
            if max_gain_take_profit_conditions and current_buy_price > 0:
                max_gain_tp_results = []
                for condition in max_gain_take_profit_conditions:
                    threshold_value = condition.get('value', 0) # 直接使用数值
                    condition_type = condition.get('condition', '')
                    # max_gain_during_holding 转换为百分比形式进行比较
                    max_gain_pct = max_gain_during_holding * 100
                    
                    result = False
                    if condition_type == "大于":
                        result = max_gain_pct > threshold_value
                    elif condition_type == "大于等于":
                        result = max_gain_pct >= threshold_value
                    elif condition_type == "小于":
                        result = max_gain_pct < threshold_value
                    elif condition_type == "小于等于":
                        result = max_gain_pct <= threshold_value
                    elif condition_type == "等于":
                        result = abs(max_gain_pct - threshold_value) < 0.01
                    
                    if result:
                        max_gain_tp_results.append(True)
                        take_profit_reasons.append(f"最大浮盈{max_gain_pct:.1f}% {condition_type} {threshold_value}% (止盈触发)")
                    else:
                        max_gain_tp_results.append(False)
                
                if max_gain_tp_results:
                    if take_profit_logic.upper() == "AND":
                        max_gain_tp_triggered_by_this_type = all(max_gain_tp_results)
                    else: # OR 逻辑
                        max_gain_tp_triggered_by_this_type = any(max_gain_tp_results)
                    if max_gain_tp_triggered_by_this_type:
                         max_gain_take_profit_triggered = True # 标记基于最大浮盈的止盈被触发

            # 新增：检查最大浮亏止盈条件
            max_loss_take_profit_triggered = False
            if max_loss_take_profit_conditions and current_buy_price > 0:
                max_loss_tp_results = []
                for condition in max_loss_take_profit_conditions:
                    threshold_value = condition.get('value', 0) # 直接使用数值
                    condition_type = condition.get('condition', '')
                    sell_ratio = condition.get('sell_ratio', 100) # 获取卖出比例
                    # max_loss_during_holding 转换为百分比形式进行比较 (注意：这是负数或0)
                    max_loss_pct = max_loss_during_holding * 100
                    
                    result = False
                    if condition_type == "大于":
                        result = max_loss_pct > threshold_value
                    elif condition_type == "大于等于":
                        result = max_loss_pct >= threshold_value
                    elif condition_type == "小于":
                        result = max_loss_pct < threshold_value
                    elif condition_type == "小于等于":
                        result = max_loss_pct <= threshold_value
                    elif condition_type == "等于":
                        result = abs(max_loss_pct - threshold_value) < 0.01
                    
                    if result:
                        max_loss_tp_results.append(True)
                        take_profit_reasons.append(f"最大浮亏{max_loss_pct:.1f}% {condition_type} {threshold_value}% (止盈触发，卖出{sell_ratio}%)")
                    else:
                        max_loss_tp_results.append(False)
                
                if max_loss_tp_results:
                    max_loss_tp_triggered_by_this_type = any(max_loss_tp_results)
                    if max_loss_tp_triggered_by_this_type:
                        max_loss_take_profit_triggered = True
            
            # 添加普通止盈条件的描述
            if normal_take_profit_triggered:
                take_profit_reasons.append("技术指标止盈")
            
            # 根据止盈逻辑合并普通止盈和浮盈条件
            if take_profit_logic.upper() == "AND":
                # AND逻辑：所有止盈条件都要满足
                all_take_profit_conditions = []
                if normal_take_profit_conditions:
                    all_take_profit_conditions.append(normal_take_profit_triggered)
                if floating_take_profit_conditions: # 基于当前浮盈的条件
                    all_take_profit_conditions.append(floating_take_profit_triggered)
                if max_gain_take_profit_conditions: # 基于最大浮盈的条件
                    all_take_profit_conditions.append(max_gain_take_profit_triggered)
                if max_loss_take_profit_conditions: # 基于最大浮亏的条件
                    all_take_profit_conditions.append(max_loss_take_profit_triggered)
                
                take_profit_triggered = all(all_take_profit_conditions) if all_take_profit_conditions else False
            else:
                # OR逻辑：任一止盈条件满足即可
                take_profit_triggered = normal_take_profit_triggered or floating_take_profit_triggered or max_gain_take_profit_triggered or max_loss_take_profit_triggered
            
            # 最终判断是否卖出（止损或止盈任一触发即卖出）
            if stop_loss_triggered and take_profit_triggered:
                should_sell = True
                sell_reason = f"止损条件触发: {', '.join(stop_loss_reasons)}; 止盈条件触发: {', '.join(take_profit_reasons)}"
            elif stop_loss_triggered:
                should_sell = True
                sell_reason = f"止损条件触发: {', '.join(stop_loss_reasons)}"
            elif take_profit_triggered:
                should_sell = True
                sell_reason = f"止盈条件触发: {', '.join(take_profit_reasons)}"
        
        # 执行卖出
        if should_sell and current_position > 0:
            # 计算卖出比例 - 从触发的条件中获取最高的卖出比例
            sell_ratio = 100.0  # 默认全部卖出
            
            # 检查止损条件中的卖出比例
            if stop_loss_triggered:
                for condition in stop_loss_conditions:
                    # 检查条件是否在卖出原因中被触发
                    indicator1 = condition.get('indicator1', '')
                    condition_value = condition.get('value', 0)
                    condition_type = condition.get('condition', '')
                    
                    # 构建可能的关键词来匹配卖出原因
                    potential_keywords = [
                        indicator1,
                        f"浮亏超过{condition_value}%",
                        f"最大浮盈",  # 对于最大浮盈指标
                        f"最大浮亏"   # 对于最大浮亏指标
                    ]
                    
                    if any(keyword in sell_reason for keyword in potential_keywords if keyword):
                        condition_sell_ratio = condition.get('sell_ratio', 100)
                        sell_ratio = max(sell_ratio, condition_sell_ratio)  # 取最大卖出比例
            
            # 检查止盈条件中的卖出比例
            if take_profit_triggered:
                for condition in take_profit_conditions:
                    # 检查条件是否在卖出原因中被触发
                    indicator1 = condition.get('indicator1', '')
                    condition_value = condition.get('value', 0)
                    condition_type = condition.get('condition', '')
                    
                    # 构建可能的关键词来匹配卖出原因
                    potential_keywords = [
                        indicator1,
                        f"浮盈超过{condition_value}%",
                        f"最大浮盈",  # 对于最大浮盈指标
                        f"最大浮亏"   # 对于最大浮亏指标
                    ]
                    
                    if any(keyword in sell_reason for keyword in potential_keywords if keyword):
                        condition_sell_ratio = condition.get('sell_ratio', 100)
                        sell_ratio = max(sell_ratio, condition_sell_ratio)  # 取最大卖出比例
            
            # 确保卖出比例在合理范围内
            sell_ratio = min(100.0, max(1.0, sell_ratio))
            
            # 计算实际卖出股数
            shares_to_sell = int(current_position * (sell_ratio / 100.0))
            if shares_to_sell <= 0:
                shares_to_sell = 1  # 至少卖出1股
            elif shares_to_sell > current_position:
                shares_to_sell = current_position  # 最多卖出全部持仓
            
            # 执行卖出交易
            sell_price_with_slippage = current_price * (1 - slippage)
            sell_value_amount = shares_to_sell * sell_price_with_slippage
            commission = sell_value_amount * commission_rate
            stamp_duty = sell_value_amount * stamp_duty_rate
            cash[date] = cash[prev_date] + sell_value_amount - commission - stamp_duty
            
            # 更新持仓
            remaining_position = current_position - shares_to_sell
            positions[date] = remaining_position
            
            # 计算交易指标 - 使用实际交易天数
            holding_days = 0
            if current_buy_date:
                buy_idx = data.index.get_loc(current_buy_date)
                sell_idx = data.index.get_loc(date)
                holding_days = sell_idx - buy_idx + 1  # 包含买入当天
            # 对于部分卖出，计算这部分的收益率
            trade_return_pct = ((current_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
            
            # 计算交易回撤：从持仓期间最高点到当前卖出价的回撤幅度
            trade_drawdown_pct = 0.0
            if max_price_during_holding > 0: # 确保最高价大于0以避免除零错误
                trade_drawdown_pct = ((max_price_during_holding - current_price) / max_price_during_holding) * 100
            
            # 计算最大本金亏损幅度
            max_capital_loss_pct = 0
            if current_buy_price > 0 and min_price_during_holding != float('inf'): # 确保min_price被有效记录
                max_capital_loss_pct = max(0, ((current_buy_price - min_price_during_holding) / current_buy_price) * 100)

            # 记录交易
            trades.append({
                '买入日期': current_buy_date,
                '卖出日期': date,
                '买入价格': current_buy_price,
                '卖出价格': current_price,
                '持仓天数': holding_days,
                '交易收益率(%)': trade_return_pct,
                '最大浮盈(%)': max_gain_during_holding * 100,  # 乘以100用于显示和记录
                '交易回撤(%)': trade_drawdown_pct,  # 实际计算的交易回撤
                '最大本金亏损幅度(%)': max_capital_loss_pct, # 新增字段
                '卖出原因': sell_reason
            })
            
            # 保存用于打印的值（在重置之前）
            max_gain_for_print = max_gain_during_holding * 100
            
            # 重置持仓相关变量
            current_position = 0
            positions[date] = 0
            current_buy_price = 0
            current_buy_date = None
            max_gain_during_holding = 0
            max_price_during_holding = 0
            min_price_during_holding = float('inf') # 重置最低价格跟踪
            executed_sell_signals[date] = 1
            
            print(f"卖出执行: {date}, 价格: {current_price}, 原因: {sell_reason}")
            print(f"  交易收益: {trade_return_pct:.2f}%, 最大浮盈: {max_gain_for_print:.2f}%, 交易回撤: {trade_drawdown_pct:.2f}%")
        
        # 执行买入 (只在没有持仓且有买入信号时)
        elif current_position == 0 and buy_signals[date] == 1:
            buy_price_with_slippage = current_price * (1 + slippage)
            max_shares = int(cash[prev_date] / (buy_price_with_slippage * (1 + commission_rate)))
            
            if max_shares > 0:
                buy_value_amount = max_shares * buy_price_with_slippage
                commission = buy_value_amount * commission_rate
                total_cost = buy_value_amount + commission
                
                if total_cost <= cash[prev_date]:
                    cash[date] = cash[prev_date] - total_cost
                    positions[date] = max_shares
                    current_position = max_shares
                    current_buy_price = current_price
                    current_buy_date = date
                    # 重置跟踪变量
                    max_gain_during_holding = 0
                    max_price_during_holding = current_price
                    min_price_during_holding = current_price # 初始化持仓期间最低价为买入价
                    executed_buy_signals[date] = 1
                    
                    print(f"买入执行: {date}, 价格: {current_price}, 数量: {max_shares}")
        
        # 更新持仓市值和组合价值
        holdings[date] = positions[date] * current_price
        portfolio_value[date] = cash[date] + holdings[date]
    
    # 如果最后仍有持仓，按最后价格平仓
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        
        # 计算实际交易天数
        holding_days = 0
        if current_buy_date:
            buy_idx = data.index.get_loc(current_buy_date)
            final_idx = data.index.get_loc(final_date)
            holding_days = final_idx - buy_idx + 1  # 包含买入当天
        
        trade_return_pct = ((final_price / current_buy_price) - 1) * 100 if current_buy_price > 0 else 0
        
        # 确保最后一天的浮盈也被记录
        if current_buy_price > 0:
            final_gain_pct = (final_price / current_buy_price) - 1 # 小数形式
            max_gain_during_holding = max(max_gain_during_holding, final_gain_pct) # 直接使用小数
            max_price_during_holding = max(max_price_during_holding, final_price)
            min_price_during_holding = min(min_price_during_holding, final_price) # 更新持仓期间最低价
        
        # 计算期末交易回撤
        trade_drawdown_pct = 0.0
        if max_price_during_holding > 0: # 确保最高价大于0
            trade_drawdown_pct = ((max_price_during_holding - final_price) / max_price_during_holding) * 100
        
        # 计算期末最大本金亏损幅度
        max_capital_loss_pct_final = 0
        if current_buy_price > 0 and min_price_during_holding != float('inf'):
             max_capital_loss_pct_final = ((current_buy_price - min_price_during_holding) / current_buy_price) * 100

        trades.append({
            '买入日期': current_buy_date,
            '卖出日期': final_date,
            '买入价格': current_buy_price,
            '卖出价格': final_price,
            '持仓天数': holding_days,
            '交易收益率(%)': trade_return_pct,
            '最大浮盈(%)': max_gain_during_holding * 100, # 乘以100用于显示和记录
            '交易回撤(%)': trade_drawdown_pct,
            '最大本金亏损幅度(%)': max_capital_loss_pct_final, # 新增字段
            '卖出原因': '期末平仓'
        })
    
    # 计算统计指标
    total_days = (data.index[-1] - data.index[0]).days
    total_years = total_days / 365.0
    
    total_return = (portfolio_value.iloc[-1] / initial_capital) - 1
    annual_return = (1 + total_return) ** (1 / total_years) - 1 if total_years > 0 else 0
    
    cumulative_max = portfolio_value.cummax()
    drawdown = (portfolio_value - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()
    
    daily_returns = portfolio_value.pct_change().fillna(0)
    sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() != 0 else 0
    
    # 交易统计
    num_trades = len(trades)
    win_count = sum(1 for trade in trades if trade['交易收益率(%)'] > 0)
    loss_count = num_trades - win_count
    
    win_rate = win_count / num_trades if num_trades > 0 else 0
    
    total_profit = sum(trade['交易收益率(%)'] for trade in trades if trade['交易收益率(%)'] > 0)
    total_loss = sum(abs(trade['交易收益率(%)']) for trade in trades if trade['交易收益率(%)'] < 0)
    
    avg_profit = total_profit / win_count if win_count > 0 else 0
    avg_loss = total_loss / loss_count if loss_count > 0 else 0
    profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0
    
    # 创建结果
    results_df = pd.DataFrame({
        '收盘价': data['收盘'],
        '买入信号': executed_buy_signals,
        '卖出信号': executed_sell_signals,
        '持仓量': positions,
        '现金': cash,
        '组合价值': portfolio_value
    })
    
    stats_dict = {
        '总收益率': f"{total_return:.2%}",
        '年化收益率': f"{annual_return:.2%}",
        '最大回撤': f"{abs(max_drawdown):.2%}",
        '夏普比率': f"{sharpe_ratio:.2f}",
        '交易次数': num_trades,
        '胜率': f"{win_rate:.2%}",
        '平均盈利(%)': f"{avg_profit:.2f}",
        '平均亏损(%)': f"{avg_loss:.2f}",
        '平均盈亏比': f"{profit_loss_ratio:.2f}",
        '期望收益(%)': f"{win_rate * avg_profit - (1 - win_rate) * avg_loss:.2f}"
    }
    
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    return results_df, stats_dict, trade_log_df


def _generate_signals_with_market_conditions(data, market_conditions, industry_conditions, buy_conditions, logic_operator="OR", market_data=None, stock_industry=None, debugger=None):
    """
    根据总量条件、行业条件和个股条件生成交易信号
    
    Args:
        data: 股票数据DataFrame
        market_conditions: 总量条件列表
        industry_conditions: 行业条件列表
        buy_conditions: 个股买入条件列表
        logic_operator: 个股条件的逻辑操作符，"OR" 或 "AND"
        market_data: 市场结构数据
        stock_industry: 股票所属行业
        debugger: 调试器实例，可选
    """
    if debugger:
        print(f"[DEBUG] 信号生成: 调试器已传入, 启用状态={debugger.enable_debug}")
    else:
        print(f"[DEBUG] 信号生成: 调试器为None")
    
    import pandas as pd
    import numpy as np
    
    # 如果没有任何条件，返回全零信号
    if not market_conditions and not industry_conditions and not buy_conditions:
        return pd.Series(0, index=data.index)
    
    # 先生成个股条件的信号
    stock_signals = _generate_signals(data, buy_conditions, logic_operator, debugger)
    
    # 如果没有总量条件和行业条件，直接返回个股信号
    if not market_conditions and not industry_conditions:
        return stock_signals
    
    # 创建最终信号序列
    final_signals = pd.Series(0, index=data.index)
    
    # 遍历每个日期，检查总量条件和行业条件
    for date in data.index:
        date_str = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)
        
        # 首先检查个股条件是否满足
        if stock_signals.loc[date] == 0:
            # 如果开启调试，记录个股条件未满足的情况
            if debugger and debugger.enable_debug:
                stock_data = data.loc[date].to_dict() if date in data.index else {}
                # 个股条件未满足时，最终信号必然为0
                debugger.record_signal_check(
                    date_str, 'buy', buy_conditions, 
                    [False] * len(buy_conditions), 0, stock_data
                )
            continue
        
        # 检查总量条件
        market_condition_met = _check_market_conditions(market_data, date, market_conditions)
        
        # 检查行业条件  
        industry_condition_met = _check_industry_conditions(market_data, date, stock_industry, industry_conditions)
        
        # 只有所有条件都满足才能买入
        if market_condition_met and industry_condition_met:
            final_signals.loc[date] = 1
        
        # 记录调试信息
        if debugger and debugger.enable_debug:
            stock_data = data.loc[date].to_dict() if date in data.index else {}
            final_signal = final_signals.loc[date]
            
            # 记录市场条件检查结果
            debugger.record_market_condition_check(
                date_str, 'market', market_condition_met,
                {'conditions': market_conditions, 'result': market_condition_met}
            )
            
            # 记录行业条件检查结果
            debugger.record_market_condition_check(
                date_str, 'industry', industry_condition_met,
                {'conditions': industry_conditions, 'result': industry_condition_met}
            )
    
    return final_signals

def _generate_signals(data, conditions, logic_operator="OR", debugger=None):
    """
    根据条件列表生成交易信号
    
    Args:
        data: 股票数据DataFrame
        conditions: 条件列表
        logic_operator: 逻辑操作符，"OR" 或 "AND"
        debugger: 调试器实例，可选
    """
    if debugger:
        print(f"[DEBUG] _generate_signals: 调试器已传入, 启用状态={debugger.enable_debug}, 条件数={len(conditions)}")
    else:
        print(f"[DEBUG] _generate_signals: 调试器为None, 条件数={len(conditions) if conditions else 0}")
    import pandas as pd
    import numpy as np
    
    if not conditions:
        return pd.Series(0, index=data.index)
    
    signals_list = []
    
    for condition in conditions:
        indicator1 = condition.get('indicator1', '')
        condition_type = condition.get('condition', '')
        indicator2 = condition.get('indicator2', '')
        use_value = condition.get('use_value', False)
        value = condition.get('value', 0)
        
        signal = pd.Series(0, index=data.index)
        
        # 跳过浮盈浮亏条件和最大浮盈浮亏指标，这些在回测循环中处理
        if indicator1 in ['浮盈超过', '浮亏超过', '最大浮盈', '最大浮亏'] or condition_type == '百分比条件':
            continue
        
        if indicator1 in data.columns:
            if use_value:
                if condition_type == "大于":
                    signal = (data[indicator1] > value).astype(int)
                elif condition_type == "小于":
                    signal = (data[indicator1] < value).astype(int)
                elif condition_type == "等于":
                    signal = (data[indicator1] == value).astype(int)
                elif condition_type == "大于等于":
                    signal = (data[indicator1] >= value).astype(int)
                elif condition_type == "小于等于":
                    signal = (data[indicator1] <= value).astype(int)
            else:
                if indicator2 in data.columns:
                    if condition_type == "大于":
                        signal = (data[indicator1] > data[indicator2]).astype(int)
                    elif condition_type == "小于":
                        signal = (data[indicator1] < data[indicator2]).astype(int)
                    elif condition_type == "等于":
                        signal = (data[indicator1] == data[indicator2]).astype(int)
                    elif condition_type == "大于等于":
                        signal = (data[indicator1] >= data[indicator2]).astype(int)
                    elif condition_type == "小于等于":
                        signal = (data[indicator1] <= data[indicator2]).astype(int)
        
        signals_list.append(signal)
    
    # 根据逻辑操作符合并信号
    if signals_list:
        combined_signal = signals_list[0]
        for signal in signals_list[1:]:
            if logic_operator.upper() == "AND":
                combined_signal &= signal  # AND 逻辑
            else:  # 默认为 OR 逻辑
                combined_signal |= signal  # OR 逻辑
        
        # 转换为交叉信号 (只在从0变为1时触发)
        combined_signal = ((combined_signal.shift(1) == 0) & (combined_signal == 1)).astype(int)
        
        # 如果开启调试模式，记录每天的条件检查结果
        if debugger and debugger.enable_debug:
            _record_daily_signal_debug(data, conditions, signals_list, combined_signal, logic_operator, debugger)
        
        return combined_signal
    
    return pd.Series(0, index=data.index)
def _record_daily_signal_debug(data, conditions, signals_list, final_signal, logic_operator, debugger):
    """记录每日信号调试信息的辅助函数"""
    try:
        # 遍历每一天，记录条件检查结果
        for date in data.index:
            date_str = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)
            stock_data = data.loc[date].to_dict() if date in data.index else {}
            
            # 获取每个条件在这一天的结果
            condition_results = []
            for i, condition in enumerate(conditions):
                if i < len(signals_list):
                    # 获取原始信号（交叉之前的信号）
                    raw_signal = signals_list[i].loc[date] if date in signals_list[i].index else 0
                    condition_results.append(bool(raw_signal))
                else:
                    condition_results.append(False)
            
            # 获取最终信号
            final_signal_value = final_signal.loc[date] if date in final_signal.index else 0
            
            # 如果启用调试模式，输出到控制台
            if debugger and debugger.enable_debug and final_signal_value == 1:
                print(f"\n=== {debugger.stock_code} {date_str} 买入信号触发 ===")
                # 显示关键数据
                key_indicators = ['收盘', 'MA5', 'MA30', 'RSI6', 'ADX']
                data_parts = []
                for indicator in key_indicators:
                    if indicator in stock_data:
                        value = stock_data[indicator]
                        if isinstance(value, (int, float)):
                            data_parts.append(f"{indicator}:{value:.2f}")
                        else:
                            data_parts.append(f"{indicator}:{value}")
                if data_parts:
                    print(f"关键数据: {' | '.join(data_parts)}")
                
                # 显示条件检查结果
                for i, (condition, result) in enumerate(zip(conditions, condition_results)):
                    status = "[OK]" if result else "[ERROR]"
                    indicator1 = condition.get('indicator1', f'条件{i+1}')
                    condition_type = condition.get('condition', '')
                    if condition.get('use_value', False):
                        value = condition.get('value', 0)
                        actual_value = stock_data.get(indicator1, 'N/A')
                        print(f"- {status} {indicator1}({actual_value}) {condition_type} {value}")
                    else:
                        indicator2 = condition.get('indicator2', '')
                        value1 = stock_data.get(indicator1, 'N/A')
                        value2 = stock_data.get(indicator2, 'N/A')
                        print(f"- {status} {indicator1}({value1}) {condition_type} {indicator2}({value2})")
                
                print(f"结果: 买入信号触发 ({logic_operator}逻辑)")
            
            # 记录到调试器（如果可用）
            if debugger:
                debugger.record_signal_check(
                    date_str, 'buy', conditions, condition_results, 
                    final_signal_value, stock_data
                )
    except Exception as e:
        # 如果调试记录失败，不影响主要功能
        if debugger:
            print(f"[WARNING] 调试信息记录失败: {str(e)}")

# === End Helper function ===

class DebugInfoWindow(QMainWindow):
    """调试信息查看窗口"""
    
    def __init__(self, debugger_manager, parent=None):
        super().__init__(parent)
        self.debugger_manager = debugger_manager
        self.setWindowTitle("回测调试信息查看器")
        self.resize(900, 700)
        
        # 创建中央widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # 创建工具栏
        toolbar_layout = QHBoxLayout()
        
        # 股票选择下拉框
        toolbar_layout.addWidget(QLabel("选择股票:"))
        self.stock_combo = QComboBox()
        self.stock_combo.currentTextChanged.connect(self._on_stock_changed)
        toolbar_layout.addWidget(self.stock_combo)
        
        # 导出按钮
        export_btn = QPushButton("导出当前股票调试报告")
        export_btn.clicked.connect(self._export_current_stock_report)
        toolbar_layout.addWidget(export_btn)
        
        # 导出全部按钮
        export_all_btn = QPushButton("导出所有股票调试报告")
        export_all_btn.clicked.connect(self._export_all_reports)
        toolbar_layout.addWidget(export_all_btn)
        
        toolbar_layout.addStretch()
        layout.addLayout(toolbar_layout)
        
        # 创建文本显示区域
        self.debug_text = QTextEdit()
        self.debug_text.setReadOnly(True)
        self.debug_text.setFont(QFont("Courier", 9))  # 使用等宽字体
        layout.addWidget(self.debug_text)
        
        # 加载股票列表
        self._load_stock_list()
        
        # 显示总体统计信息
        self._show_summary()
    
    def _load_stock_list(self):
        """加载有调试信息的股票列表"""
        try:
            summary = self.debugger_manager.get_global_summary()
            stocks = list(summary.get('stocks_stats', {}).keys())
            
            self.stock_combo.addItem("-- 总体统计 --")
            for stock in stocks:
                self.stock_combo.addItem(stock)
                
        except Exception as e:
            self.debug_text.append(f"[ERROR] 加载股票列表失败: {str(e)}")
    
    def _on_stock_changed(self, stock_code):
        """股票选择变化时的处理"""
        if stock_code == "-- 总体统计 --":
            self._show_summary()
        else:
            self._show_stock_debug_info(stock_code)
    
    def _show_summary(self):
        """显示总体统计信息"""
        try:
            summary = self.debugger_manager.get_global_summary()
            
            text = "=== 调试信息总体统计 ===\n\n"
            text += f"启用调试的股票数量: {summary['debug_enabled_stocks']}\n"
            text += f"总交易日数: {summary['total_days']}\n"
            text += f"总信号记录数: {summary['total_signals']}\n"
            text += f"触发信号次数: {summary['triggered_signals']}\n\n"
            
            if summary['stocks_stats']:
                text += "各股票统计信息:\n"
                text += "-" * 50 + "\n"
                
                for stock, stats in summary['stocks_stats'].items():
                    text += f"\n{stock}:\n"
                    text += f"  交易日数: {stats.get('total_days', 0)}\n"
                    text += f"  信号记录: {stats.get('total_records', 0)}\n"
                    text += f"  买入信号: {stats.get('buy_signals', 0)}\n"
                    text += f"  卖出信号: {stats.get('sell_signals', 0)}\n"
                    text += f"  触发次数: {stats.get('triggered_signals', 0)}\n"
            
            text += "\n\n提示: 选择具体股票可查看详细的每日调试信息"
            
            self.debug_text.setText(text)
            
        except Exception as e:
            self.debug_text.setText(f"[ERROR] 显示统计信息失败: {str(e)}")
    
    def _show_stock_debug_info(self, stock_code):
        """显示指定股票的调试信息"""
        try:
            debugger = self.debugger_manager.get_debugger(stock_code)
            if not debugger or not debugger.enable_debug:
                self.debug_text.setText(f"股票 {stock_code} 没有调试信息")
                return
            
            # 获取所有日期的调试信息
            text = f"=== {stock_code} 详细调试信息 ===\n\n"
            
            if not debugger.daily_records:
                text += "没有找到调试记录"
            else:
                # 按日期排序显示
                for date in sorted(debugger.daily_records.keys()):
                    daily_info = debugger.get_daily_debug_info(date)
                    text += daily_info + "\n\n"
            
            self.debug_text.setText(text)
            
        except Exception as e:
            self.debug_text.setText(f"[ERROR] 显示股票调试信息失败: {str(e)}")
    
    def _export_current_stock_report(self):
        """导出当前选中股票的调试报告"""
        try:
            current_stock = self.stock_combo.currentText()
            if current_stock == "-- 总体统计 --":
                QMessageBox.information(self, "导出报告", "请先选择具体股票")
                return
            
            debugger = self.debugger_manager.get_debugger(current_stock)
            if not debugger:
                QMessageBox.warning(self, "导出报告", f"股票 {current_stock} 没有调试信息")
                return
            
            # 选择保存位置
            file_path, _ = QFileDialog.getSaveFileName(
                self, f"导出 {current_stock} 调试报告", 
                f"{current_stock}_debug_report.txt",
                "文本文件 (*.txt);;所有文件 (*)"
            )
            
            if file_path:
                result = debugger.export_debug_report(file_path)
                QMessageBox.information(self, "导出完成", result)
                
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"导出调试报告时出错: {str(e)}")
    
    def _export_all_reports(self):
        """导出所有股票的调试报告"""
        try:
            # 选择保存目录
            dir_path = QFileDialog.getExistingDirectory(self, "选择保存目录")
            if not dir_path:
                return
            
            results = self.debugger_manager.export_all_reports(dir_path)
            
            if results:
                message = "导出完成:\n\n" + "\n".join(results)
                QMessageBox.information(self, "批量导出完成", message)
            else:
                QMessageBox.information(self, "批量导出", "没有调试信息可导出")
                
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"批量导出调试报告时出错: {str(e)}")


class StrategyChartWindow(QMainWindow):
    """策略累计收益率图表独立窗口"""
    def __init__(self, title, dates, cumulative_returns, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        
        # 保存数据
        self.dates = dates
        self.cumulative_returns = cumulative_returns
        
        # 创建主窗口部件
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        
        # 创建图表
        self.figure = Figure(figsize=(12, 8))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        
        # 添加到布局
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        
        # 绘制图表
        self.plot_data()
        
        # 设置窗口大小（80%屏幕）
        screen = QApplication.primaryScreen().geometry()
        self.resize(int(screen.width() * 0.8), int(screen.height() * 0.8))
        
        # 添加十字线功能
        self.crosshair_visible = False
        self.horizontal_line = None
        self.vertical_line = None
        self.text_annotation = None
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('axes_enter_event', self.on_axes_enter)
        self.canvas.mpl_connect('axes_leave_event', self.on_axes_leave)
    
    def plot_data(self):
        """绘制图表数据"""
        try:
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            
            # 将累计收益率转换为百分比
            cumulative_returns_pct = [r * 100 for r in self.cumulative_returns]
            
            # 确保日期格式正确
            import pandas as pd
            pd_dates = pd.to_datetime(self.dates)
            datetime_dates = [d.to_pydatetime() for d in pd_dates]
            
            # 绘制累计收益率曲线
            ax.plot(datetime_dates, cumulative_returns_pct, linewidth=2, color='blue', label='策略累计收益率')
            
            # 添加零轴参考线
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.7, linewidth=0.8)
            
            # 设置X轴范围和日期格式
            if len(datetime_dates) > 0:
                from matplotlib.dates import MonthLocator, WeekdayLocator, DateFormatter
                
                # 设置X轴显示范围
                ax.set_xlim(min(datetime_dates), max(datetime_dates))
                
                date_range = (max(datetime_dates) - min(datetime_dates)).days
                if date_range > 365:
                    ax.xaxis.set_major_locator(MonthLocator(interval=3))
                    ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
                elif date_range > 90:
                    ax.xaxis.set_major_locator(MonthLocator())
                    ax.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
                else:
                    ax.xaxis.set_major_locator(WeekdayLocator())
                    ax.xaxis.set_major_formatter(DateFormatter('%m-%d'))
            
            # 旋转日期标签
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            
            # 设置图表样式
            ax.set_title('策略累计收益率走势', fontsize=16, fontweight='bold')
            ax.set_xlabel('日期', fontsize=14)
            ax.set_ylabel('累计收益率 (%)', fontsize=14)
            ax.grid(True, alpha=0.3)
            
            # 添加统计信息
            if len(cumulative_returns_pct) > 0:
                final_return = cumulative_returns_pct[-1]
                max_return = max(cumulative_returns_pct)
                min_return = min(cumulative_returns_pct)
                info_text = f'最终收益率: {final_return:.2f}%\n最高收益率: {max_return:.2f}%\n最低收益率: {min_return:.2f}%'
                ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
                       verticalalignment='top', bbox=dict(boxstyle='round', 
                       facecolor='lightblue', alpha=0.8), fontsize=12)
            
            # 调整布局
            self.figure.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            print(f"绘制策略图表时出错: {e}")
    
    def on_axes_enter(self, event):
        """鼠标进入坐标轴区域时显示十字线"""
        self.crosshair_visible = True
        
    def on_axes_leave(self, event):
        """鼠标离开坐标轴区域时隐藏十字线"""
        self.crosshair_visible = False
        self.remove_crosshair()
        self.canvas.draw_idle()
    
    def on_mouse_move(self, event):
        """处理鼠标移动事件，更新十字线位置"""
        if not event.inaxes or not self.crosshair_visible:
            return
            
        ax = event.inaxes
        x, y = event.xdata, event.ydata
        
        # 移除旧的十字线
        self.remove_crosshair()
        
        # 绘制新的十字线
        self.horizontal_line = ax.axhline(y=y, color='gray', linestyle='--', alpha=0.5, zorder=1)
        self.vertical_line = ax.axvline(x=x, color='gray', linestyle='--', alpha=0.5, zorder=1)
        
        # 获取最近的数据点
        try:
            import pandas as pd
            import matplotlib.dates as mdates
            from matplotlib.dates import num2date
            
            # 将日期转换为matplotlib日期数值
            pd_dates = pd.to_datetime(self.dates)
            datetime_dates = [d.to_pydatetime() for d in pd_dates]
            date_nums = [mdates.date2num(d) for d in datetime_dates]
            
            if date_nums and len(date_nums) > 0:
                # 找到最接近的数据点
                distances = [abs(dn - x) for dn in date_nums]
                min_idx = distances.index(min(distances))
                
                if 0 <= min_idx < len(self.cumulative_returns):
                    closest_date = datetime_dates[min_idx]
                    closest_value = self.cumulative_returns[min_idx] * 100  # 转为百分比
                    
                    # 格式化显示文本
                    date_str = closest_date.strftime('%Y-%m-%d')
                    text = f"日期: {date_str}\\n收益率: {closest_value:.2f}%"
                else:
                    # 如果无法找到数据点，显示鼠标位置
                    mouse_date = num2date(x)
                    text = f"日期: {mouse_date.strftime('%Y-%m-%d')}\\n数值: {y:.2f}%"
            else:
                # 如果没有日期数据，显示坐标
                text = f"x: {x:.2f}, y: {y:.2f}"
                
        except Exception as e:
            # 如果出错，显示基本坐标信息
            try:
                mouse_date = num2date(x)
                text = f"日期: {mouse_date.strftime('%Y-%m-%d')}\\n数值: {y:.2f}%"
            except:
                text = f"x: {x:.2f}, y: {y:.2f}"
        
        # 确定文本位置
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        
        # 根据鼠标位置调整文本位置，避免超出边界
        if x > (xlim[0] + xlim[1]) / 2:
            # 鼠标在右侧，文本放左侧
            text_x = x - (xlim[1] - xlim[0]) * 0.15
            ha = 'right'
        else:
            # 鼠标在左侧，文本放右侧
            text_x = x + (xlim[1] - xlim[0]) * 0.02
            ha = 'left'
            
        if y > (ylim[0] + ylim[1]) / 2:
            # 鼠标在上方，文本放下方
            text_y = y - (ylim[1] - ylim[0]) * 0.1
            va = 'top'
        else:
            # 鼠标在下方，文本放上方
            text_y = y + (ylim[1] - ylim[0]) * 0.02
            va = 'bottom'
        
        self.text_annotation = ax.text(text_x, text_y, text,
                                      bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
                                      ha=ha, va=va, fontsize=9)
                                      
        self.canvas.draw_idle()
    
    def remove_crosshair(self):
        """移除十字线和注释"""
        try:
            if self.horizontal_line:
                try:
                    self.horizontal_line.remove()
                except:
                    # 如果remove()失败，尝试设置为不可见
                    self.horizontal_line.set_visible(False)
                self.horizontal_line = None
            if self.vertical_line:
                try:
                    self.vertical_line.remove()
                except:
                    # 如果remove()失败，尝试设置为不可见
                    self.vertical_line.set_visible(False)
                self.vertical_line = None
            if self.text_annotation:
                try:
                    self.text_annotation.remove()
                except:
                    # 如果remove()失败，尝试设置为不可见
                    self.text_annotation.set_visible(False)
                self.text_annotation = None
        except Exception as e:
            # 忽略清理过程中的错误
            pass

class DailyReturnsChartWindow(QMainWindow):
    """策略每日收益率图表独立窗口"""
    def __init__(self, title, dates, daily_returns, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        
        # 保存数据
        self.dates = dates
        self.daily_returns = daily_returns
        
        # 设置窗口大小
        self.resize(1200, 700)
        
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 创建布局
        layout = QVBoxLayout()
        central_widget.setLayout(layout)
        
        # 创建matplotlib图表
        self.figure = Figure(figsize=(12, 8))
        self.canvas = FigureCanvas(self.figure)
        
        # 创建工具栏
        toolbar = NavigationToolbar(self.canvas, self)
        
        # 添加到布局
        layout.addWidget(toolbar)
        layout.addWidget(self.canvas)
        
        # 添加十字线功能
        self.crosshair_visible = False
        self.horizontal_line = None
        self.vertical_line = None
        self.text_annotation = None
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('axes_enter_event', self.on_axes_enter)
        self.canvas.mpl_connect('axes_leave_event', self.on_axes_leave)
        
        # 绘制图表
        self.plot_data()
    
    def plot_data(self):
        """绘制图表数据"""
        try:
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            
            # 将每日收益率转换为百分比
            daily_returns_pct = [r * 100 for r in self.daily_returns]
            
            # 使用索引位置而不是真实日期来避免非交易日空隙
            x_positions = list(range(len(self.dates)))  # 使用连续的索引位置
            
            # 绘制每日收益率柱状图
            colors = ['green' if r >= 0 else 'red' for r in daily_returns_pct]
            bars = ax.bar(x_positions, daily_returns_pct, color=colors, alpha=0.7, width=0.8, label='每日收益率')
            
            # 设置X轴标签为日期，但位置是连续的索引
            if len(self.dates) > 0:
                # 根据数据点数量决定显示哪些日期标签
                if len(self.dates) <= 15:
                    # 少于15个点，显示所有日期
                    tick_positions = x_positions
                    tick_labels = [d.strftime('%m-%d') if hasattr(d, 'strftime') else str(d) for d in self.dates]
                elif len(self.dates) <= 50:
                    # 50个点以内，每隔几个显示一个
                    step = max(1, len(self.dates) // 10)
                    tick_positions = x_positions[::step]
                    tick_labels = [self.dates[i].strftime('%m-%d') if hasattr(self.dates[i], 'strftime') else str(self.dates[i]) for i in range(0, len(self.dates), step)]
                else:
                    # 超过50个点，显示更少的标签
                    step = max(1, len(self.dates) // 12)
                    tick_positions = x_positions[::step]
                    tick_labels = [self.dates[i].strftime('%m-%d') if hasattr(self.dates[i], 'strftime') else str(self.dates[i]) for i in range(0, len(self.dates), step)]
                
                ax.set_xticks(tick_positions)
                ax.set_xticklabels(tick_labels, rotation=45)
            
            # 启用网格
            ax.grid(True, alpha=0.3)
            
            # 添加零轴参考线
            ax.axhline(y=0, color='gray', linestyle='-', alpha=0.8, linewidth=1)
            
            
            # 设置图表样式
            ax.set_title('策略每日收益率走势', fontsize=16, fontweight='bold')
            ax.set_xlabel('日期', fontsize=14)
            ax.set_ylabel('每日收益率 (%)', fontsize=14)
            ax.grid(True, alpha=0.3)
            
            # 添加统计信息
            if len(daily_returns_pct) > 0:
                avg_return = sum(daily_returns_pct) / len(daily_returns_pct)
                max_return = max(daily_returns_pct)
                min_return = min(daily_returns_pct)
                positive_days = sum(1 for r in daily_returns_pct if r > 0)
                total_days = len(daily_returns_pct)
                win_rate = (positive_days / total_days) * 100 if total_days > 0 else 0
                
                stats_text = f'平均日收益: {avg_return:.2f}%\n最大日收益: {max_return:.2f}%\n最小日收益: {min_return:.2f}%\n胜率: {win_rate:.1f}%\n总交易日: {total_days}'
                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=12,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
            
            # 调整布局
            self.figure.tight_layout()
            
            # 刷新画布
            self.canvas.draw()
            
        except Exception as e:
            logger.error(f"绘制每日收益率弹窗图表时出错: {str(e)}", exc_info=True)
    
    def on_axes_enter(self, event):
        """鼠标进入坐标轴区域时显示十字线"""
        self.crosshair_visible = True
        
    def on_axes_leave(self, event):
        """鼠标离开坐标轴区域时隐藏十字线"""
        self.crosshair_visible = False
        self.remove_crosshair()
        self.canvas.draw_idle()
    
    def on_mouse_move(self, event):
        """处理鼠标移动事件，更新十字线位置"""
        if not event.inaxes or not self.crosshair_visible:
            return
            
        ax = event.inaxes
        x, y = event.xdata, event.ydata
        
        # 移除旧的十字线
        self.remove_crosshair()
        
        # 绘制新的十字线
        self.horizontal_line = ax.axhline(y=y, color='gray', linestyle='--', alpha=0.5, zorder=1)
        self.vertical_line = ax.axvline(x=x, color='gray', linestyle='--', alpha=0.5, zorder=1)
        
        # 获取最近的数据点（基于索引位置）
        try:
            # 现在x是索引位置，找到最接近的整数索引
            closest_idx = round(x)
            if 0 <= closest_idx < len(self.dates) and 0 <= closest_idx < len(self.daily_returns):
                closest_date = self.dates[closest_idx]
                closest_value = self.daily_returns[closest_idx] * 100  # 转为百分比
                
                # 格式化显示文本
                if hasattr(closest_date, 'strftime'):
                    date_str = closest_date.strftime('%Y-%m-%d')
                else:
                    date_str = str(closest_date)
                text = f"日期: {date_str}\\n收益率: {closest_value:.2f}%"
            else:
                # 如果索引超出范围，显示位置信息
                text = f"位置: {x:.1f}\\n数值: {y:.2f}%"
                
        except Exception as e:
            # 如果出错，显示基本坐标信息
            text = f"位置: {x:.1f}\\n数值: {y:.2f}%"
        
        # 确定文本位置
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        
        # 根据鼠标位置调整文本位置，避免超出边界
        if x > (xlim[0] + xlim[1]) / 2:
            # 鼠标在右侧，文本放左侧
            text_x = x - (xlim[1] - xlim[0]) * 0.15
            ha = 'right'
        else:
            # 鼠标在左侧，文本放右侧
            text_x = x + (xlim[1] - xlim[0]) * 0.02
            ha = 'left'
            
        if y > (ylim[0] + ylim[1]) / 2:
            # 鼠标在上方，文本放下方
            text_y = y - (ylim[1] - ylim[0]) * 0.1
            va = 'top'
        else:
            # 鼠标在下方，文本放上方
            text_y = y + (ylim[1] - ylim[0]) * 0.02
            va = 'bottom'
        
        self.text_annotation = ax.text(text_x, text_y, text,
                                      bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
                                      ha=ha, va=va, fontsize=9)
                                      
        self.canvas.draw_idle()
    
    def remove_crosshair(self):
        """移除十字线和注释"""
        try:
            if self.horizontal_line:
                try:
                    self.horizontal_line.remove()
                except:
                    # 如果remove()失败，尝试设置为不可见
                    self.horizontal_line.set_visible(False)
                self.horizontal_line = None
            if self.vertical_line:
                try:
                    self.vertical_line.remove()
                except:
                    # 如果remove()失败，尝试设置为不可见
                    self.vertical_line.set_visible(False)
                self.vertical_line = None
            if self.text_annotation:
                try:
                    self.text_annotation.remove()
                except:
                    # 如果remove()失败，尝试设置为不可见
                    self.text_annotation.set_visible(False)
                self.text_annotation = None
        except Exception as e:
            # 忽略清理过程中的错误
            pass

class MultiStockBacktestUI(QMainWindow):
    def __init__(self, data_dir="data"):
        # 设置异常钩子
        sys.excepthook = self._handle_exception
        
        super().__init__()
        
        # 初始化成员变量，考虑路径问题
        # 检查当前工作目录
        current_dir = os.getcwd()
        if os.path.basename(current_dir) == "总量策略":
            # 已经在总量策略目录下
            self.data_dir = data_dir
        else:
            # 不在总量策略目录下，需要添加前缀
            if os.path.exists(os.path.join("总量策略", data_dir)):
                self.data_dir = os.path.join("总量策略", data_dir)
            else:
                self.data_dir = data_dir  # 保持原样，以防其他路径配置
        
        logger.info(f"使用数据目录: {self.data_dir}")
        
        # 创建回测系统实例
        self.backtest_system = BacktestSystem()
        self.single_backtest_ui = BacktestUI()  # 创建单股票回测UI实例用于重用功能
        
        # 创建调试器管理器
        self.debugger_manager = DebuggerManager()
        
        # 获取可用股票列表
        self.available_stocks = self.backtest_system.stock_list
        logger.info(f"加载了 {len(self.available_stocks)} 个股票")
        
        # 使用自动发现机制获取所有可用指标
        try:
            self.available_indicators = TechnicalIndicators.get_all_available_indicators()
            logger.info(f"自动发现了 {len(self.available_indicators)} 个指标")
            
            # 如果自动发现的指标太少，尝试从single_backtest_ui获取作为备用
            if len(self.available_indicators) < 10:
                logger.warning("自动发现的指标数量较少，尝试从BacktestSystem获取备用指标列表")
                backup_indicators = self.single_backtest_ui.backtest_system.available_indicators
                if len(backup_indicators) > len(self.available_indicators):
                    self.available_indicators = backup_indicators
                    logger.info(f"使用备用指标列表，共 {len(self.available_indicators)} 个指标")
                    
        except Exception as e:
            logger.error(f"自动发现指标失败: {e}")
            # 如果自动发现失败，回退到原来的方法
            logger.info("回退到使用BacktestSystem的指标列表")
            self.available_indicators = self.single_backtest_ui.backtest_system.available_indicators
            logger.info(f"使用备用方法加载了 {len(self.available_indicators)} 个指标")
        
        # 确保"33信号"在指标列表中（如果没有被自动发现）
        if '33信号' not in self.available_indicators:
            self.available_indicators.append('33信号')
            logger.info("手动添加了'33信号'指标")
        
        # 确保"近期新高次数"在指标列表中（如果没有被自动发现）
        if '近期新高次数' not in self.available_indicators:
            self.available_indicators.append('近期新高次数')
            logger.info("手动添加了'近期新高次数'指标")
        
        # 添加最大浮盈和最大浮亏作为技术指标
        if '最大浮盈' not in self.available_indicators:
            self.available_indicators.append('最大浮盈')
            logger.info("手动添加了'最大浮盈'指标")
        if '最大浮亏' not in self.available_indicators:
            self.available_indicators.append('最大浮亏')
            logger.info("手动添加了'最大浮亏'指标")
        
        # 创建市场指标实例，用于获取股票名称和行业信息
        self.market_indicators = MarketIndicators(self.data_dir)
        
        # 加载行业个股对应关系
        try:
            # 先尝试从MarketIndicators加载
            self.industry_stocks_df = self.market_indicators.load_industry_stocks()
            
            # 检查返回值是否为None
            if self.industry_stocks_df is None:
                logger.warning("MarketIndicators返回None，尝试直接加载申万行业文件")
                
                # 尝试直接加载行业文件
                industry_file_paths = [
                    os.path.join(self.data_dir, "industry", "sw_industry_stocks.pkl"),           # 标准路径
                    os.path.join("总量策略", "data", "industry", "sw_industry_stocks.pkl"),      # 总量策略下的路径
                    os.path.join("data", "industry", "sw_industry_stocks.pkl"),                  # 相对路径
                    os.path.join(".", "data", "industry", "sw_industry_stocks.pkl")              # 当前目录下的路径
                ]
                
                for file_path in industry_file_paths:
                    if os.path.exists(file_path):
                        logger.info(f"找到行业文件: {file_path}")
                        try:
                            self.industry_stocks_df = pd.read_pickle(file_path)
                            logger.info(f"成功加载行业文件，包含 {len(self.industry_stocks_df)} 条记录")
                            break
                        except Exception as e:
                            logger.error(f"加载文件 {file_path} 失败: {e}")
                
                # 如果仍然没有加载成功，创建空DataFrame
                if self.industry_stocks_df is None:
                    logger.warning("未能找到或加载行业文件，创建空DataFrame")
                    self.industry_stocks_df = pd.DataFrame(columns=['代码', '名称', '行业'])
            else:
                logger.info(f"通过MarketIndicators成功加载了行业个股对应关系，共 {len(self.industry_stocks_df)} 条记录")
            
            # 创建代码到名称和行业的映射
            self.stock_info_map = {}
            
            # 创建行业列表，用于行业筛选功能
            self.industry_list = set()
            
            for _, row in self.industry_stocks_df.iterrows():
                code = row['代码']
                name = row['名称']
                industry = row['行业']
                self.stock_info_map[code] = {'name': name, 'industry': industry}
                
                # 添加行业到行业列表，确保类型为字符串
                if industry is not None:
                    # 将行业转换为字符串，避免类型混合导致排序错误
                    industry_str = str(industry).strip()
                    if industry_str:  # 只添加非空行业
                        self.industry_list.add(industry_str)
            
            # 转换为排序列表
            self.industry_list = sorted(list(self.industry_list))
            logger.info(f"收集到 {len(self.industry_list)} 个行业")
        except Exception as e:
            logger.error(f"加载行业个股对应关系失败: {e}", exc_info=True)
            logger.warning("将使用股票代码作为名称和行业")
            self.industry_stocks_df = pd.DataFrame(columns=['代码', '名称', '行业'])
            self.stock_info_map = {}
            
            # 为可用的股票创建默认映射
            for code in self.available_stocks:
                self.stock_info_map[code] = {'name': code, 'industry': '未知'}
            
            self.industry_list = []
        
        # 储存选中的股票
        self.selected_stocks = []
        
        # 存储多股票回测结果
        self.multi_results = {}
        self.aggregated_results = None
        
        # 初始化UI
        self.initUI()
        apply_screen_scaling(self, width_ratio=0.9, height_ratio=0.9, min_width=1400, min_height=900)
        logger.info("多股票回测界面初始化完成")
    
    def _show_debug_info(self):
        """显示调试信息窗口"""
        try:
            # 首先检查是否启用了调试模式
            if not hasattr(self, 'debug_mode_checkbox') or not self.debug_mode_checkbox.isChecked():
                QMessageBox.information(self, "调试信息", 
                                      "调试模式未启用。\n\n"
                                      "请在下次回测时勾选'启用调试模式'复选框以记录详细的调试信息。")
                return
            
            if not hasattr(self, 'debugger_manager') or not self.debugger_manager:
                QMessageBox.warning(self, "调试信息", "调试器管理器未初始化。")
                return
                
            # 获取调试摘要统计
            summary = self.debugger_manager.get_global_summary()
            
            if summary['debug_enabled_stocks'] == 0:
                QMessageBox.information(self, "调试信息", 
                                      "没有找到调试信息数据。\n\n"
                                      "可能的原因：\n"
                                      "1. 没有股票触发买入信号（最常见原因）\n"
                                      "2. 买入条件过于严格\n"
                                      "3. 选择的时间范围内股票行情不符合条件\n\n"
                                      "建议：\n"
                                      "• 检查交易明细表格是否有买入记录\n"
                                      "• 适当放宽买入条件\n"
                                      "• 选择更活跃的股票或时间段")
                return
            
            # 创建调试信息查看窗口
            debug_window = DebugInfoWindow(self.debugger_manager, self)
            debug_window.show()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"显示调试信息时出错: {str(e)}")
            logger.error(f"显示调试信息出错: {str(e)}")
    
    def _auto_show_debug_summary(self):
        """回测完成后自动显示调试信息摘要"""
        try:
            # 创建调试摘要信息
            debug_summary = """🎯 调试模式回测完成！

📊 调试信息输出位置：
• 详细的买入信号判断过程已输出到控制台
• 请查看程序运行窗口中的调试信息

🔍 调试信息格式：
=== 股票代码 日期 买入信号触发 ===
关键数据: 收盘价、均线等指标数值
- [OK/ERROR] 每个买入条件的检查结果
结果: 信号触发原因

💡 使用建议：
• 查找控制台中"买入信号触发"关键词
• 分析哪些条件导致信号触发
• 根据调试信息优化策略参数

📋 说明：
• 只有触发买入信号的日期才会显示调试信息
• 未触发信号的日期不会输出（避免信息过多）
• 可以滚动控制台查看所有调试记录"""

            # 使用 QMessageBox 显示摘要
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("调试信息摘要")
            msg_box.setText(debug_summary)
            msg_box.setIcon(QMessageBox.Icon.Information)
            msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)
            
            # 设置消息框大小
            msg_box.setMinimumWidth(500)
            
            # 显示消息框
            msg_box.exec()
            
        except Exception as e:
            print(f"[WARNING] 显示调试摘要时出错: {str(e)}")
    
    def _handle_exception(self, exc_type, exc_value, exc_traceback):
        """处理未捕获的异常"""
        logger.error("未捕获的异常", exc_info=(exc_type, exc_value, exc_traceback))
        QMessageBox.critical(
            self, 
            "错误", 
            f"发生错误: {exc_type.__name__}: {exc_value}\n\n请检查日志获取详细信息。"
        )
        # 调用默认的异常处理程序
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
    
    def initUI(self):
        """初始化多股票回测UI"""
        self.setWindowTitle('多股票回测系统')
        
        # 创建主布局
        main_layout = QHBoxLayout()
        
        # 创建左侧面板（设置和控制）- 改为水平两列布局
        left_panel = QWidget()
        left_main_layout = QHBoxLayout()  # 主要的水平布局
        left_panel.setLayout(left_main_layout)
        
        # 创建第一列（股票选择、策略选择、回测参数等）
        left_column1 = QWidget()
        left_layout_col1 = QVBoxLayout()
        left_column1.setLayout(left_layout_col1)
        
        # 创建第二列（交易条件）
        left_column2 = QWidget()
        left_layout_col2 = QVBoxLayout()
        left_column2.setLayout(left_layout_col2)
        
        # 股票选择区域
        stock_selection_group = QGroupBox("股票选择")
        stock_selection_layout = QVBoxLayout()
        
        # 创建水平分割器用于行业和股票的两栏布局
        stock_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # 左侧行业选择面板
        industry_panel = QWidget()
        industry_layout = QVBoxLayout()
        industry_panel.setLayout(industry_layout)
        
        # 行业面板标题和多选模式切换
        industry_header_layout = QHBoxLayout()
        industry_header_layout.addWidget(QLabel("行业列表:"))
        self.industry_multi_select_cb = QCheckBox("多选模式")
        self.industry_multi_select_cb.stateChanged.connect(self._toggle_industry_selection_mode)
        industry_header_layout.addWidget(self.industry_multi_select_cb)
        industry_layout.addLayout(industry_header_layout)
        
        # 创建行业列表控件
        self.industry_list_widget = QListWidget()
        self.industry_list_widget.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.industry_list_widget.itemSelectionChanged.connect(self._on_industry_selection_changed)
        
        # 填充行业列表
        all_item = self.industry_list_widget.addItem("全部行业")
        for industry in sorted(self.industry_list):
            # 统计该行业的股票数量
            count = sum(1 for stock in self.available_stocks 
                       if self.stock_info_map.get(stock, {}).get('industry', '') == industry)
            self.industry_list_widget.addItem(f"{industry} ({count})")
        
        # 默认选中"全部行业"
        self.industry_list_widget.setCurrentRow(0)
        
        industry_layout.addWidget(self.industry_list_widget)
        
        # 添加"选择此行业所有股票"按钮
        select_industry_btn = QPushButton("选择此行业所有股票")
        select_industry_btn.clicked.connect(self._select_industry_stocks)
        industry_layout.addWidget(select_industry_btn)
        
        # 将行业面板添加到分割器左侧
        stock_splitter.addWidget(industry_panel)
        
        # 右侧股票选择面板
        stock_panel = QWidget()
        stock_panel_layout = QVBoxLayout()
        stock_panel.setLayout(stock_panel_layout)
        
        # 右侧面板：添加标题和搜索框
        stock_header_layout = QHBoxLayout()
        self.stock_panel_title = QLabel("股票列表 (全部行业)")
        self.stock_panel_title.setStyleSheet("font-weight: bold;")
        stock_header_layout.addWidget(self.stock_panel_title)
        stock_header_layout.addStretch()
        stock_panel_layout.addLayout(stock_header_layout)
        
        # 添加搜索框
        search_layout = QHBoxLayout()
        search_label = QLabel("搜索:")
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("输入股票代码或名称进行过滤")
        self.search_edit.textChanged.connect(self._filter_stocks)
        
        search_layout.addWidget(search_label)
        search_layout.addWidget(self.search_edit)
        stock_panel_layout.addLayout(search_layout)
        
        # 使用表格显示股票，并添加复选框
        self.stock_table = QTableWidget()
        self.stock_table.setColumnCount(3)  # 改为3列：复选框列、股票代码、股票名称（移除行业列）
        self.stock_table.setHorizontalHeaderLabels(["选择", "股票代码", "股票名称"])
        self.stock_table.setRowCount(len(self.available_stocks))
        
        # 初始化时填充所有股票
        self._populate_stock_table()
        
        # 设置表格属性
        self.stock_table.setColumnWidth(0, 30)   # 设置复选框列宽
        self.stock_table.setColumnWidth(1, 80)   # 股票代码列宽
        self.stock_table.setColumnWidth(2, 120)  # 股票名称列宽
        self.stock_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)  # 禁止编辑
        
        stock_panel_layout.addWidget(self.stock_table)
        
        # 添加排除北交所股票的选项
        exclude_bse_layout = QHBoxLayout()
        self.exclude_bse_checkbox = QCheckBox("排除北交所股票 (以8或9开头)")
        self.exclude_bse_checkbox.stateChanged.connect(self._on_exclude_bse_changed)
        exclude_bse_layout.addWidget(self.exclude_bse_checkbox)
        exclude_bse_layout.addStretch()  # 添加伸展空间，使复选框左对齐
        stock_panel_layout.addLayout(exclude_bse_layout)
        
        # 添加全选/取消全选按钮
        select_buttons_layout = QHBoxLayout()
        select_all_btn = QPushButton("全选")
        select_all_btn.clicked.connect(self._select_all_stocks)
        deselect_all_btn = QPushButton("取消全选")
        deselect_all_btn.clicked.connect(self._deselect_all_stocks)
        
        select_buttons_layout.addWidget(select_all_btn)
        select_buttons_layout.addWidget(deselect_all_btn)
        stock_panel_layout.addLayout(select_buttons_layout)
        
        # 将股票面板添加到分割器右侧
        stock_splitter.addWidget(stock_panel)
        
        # 设置分割器比例 (50% : 50%)
        stock_splitter.setSizes([500, 500])
        
        # 将分割器添加到主布局
        stock_selection_layout.addWidget(stock_splitter)
        
        stock_selection_group.setLayout(stock_selection_layout)
        left_layout_col1.addWidget(stock_selection_group)  # 添加到第一列
        
        # 交易条件区域
        trading_cond_group = QGroupBox("交易条件")
        trading_cond_layout = QVBoxLayout()

        # 总量条件区域
        trading_cond_layout.addWidget(QLabel("总量条件 (市场总体环境, 全部满足才能买入):"))
        self.market_conditions_list = QListWidget()
        self.market_conditions_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        # 默认不添加总量条件
        trading_cond_layout.addWidget(self.market_conditions_list)

        # 总量条件添加/删除按钮
        market_cond_buttons_layout = QHBoxLayout()
        add_market_cond_btn = QPushButton("添加总量条件")
        add_market_cond_btn.clicked.connect(lambda: self._add_condition_dialog("market"))
        remove_market_cond_btn = QPushButton("删除选中总量条件")
        remove_market_cond_btn.clicked.connect(self._remove_selected_market_condition)
        clear_market_cond_btn = QPushButton("清空总量条件")
        clear_market_cond_btn.clicked.connect(self.market_conditions_list.clear)

        market_cond_buttons_layout.addWidget(add_market_cond_btn)
        market_cond_buttons_layout.addWidget(remove_market_cond_btn)
        market_cond_buttons_layout.addWidget(clear_market_cond_btn)
        trading_cond_layout.addLayout(market_cond_buttons_layout)

        # 行业条件区域
        trading_cond_layout.addWidget(QLabel("行业条件 (行业层面筛选, 全部满足才能买入):"))
        self.industry_conditions_list = QListWidget()
        self.industry_conditions_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        # 默认不添加行业条件
        trading_cond_layout.addWidget(self.industry_conditions_list)

        # 行业条件添加/删除按钮
        industry_cond_buttons_layout = QHBoxLayout()
        add_industry_cond_btn = QPushButton("添加行业条件")
        add_industry_cond_btn.clicked.connect(lambda: self._add_condition_dialog("industry"))
        remove_industry_cond_btn = QPushButton("删除选中行业条件")
        remove_industry_cond_btn.clicked.connect(self._remove_selected_industry_condition)
        clear_industry_cond_btn = QPushButton("清空行业条件")
        clear_industry_cond_btn.clicked.connect(self.industry_conditions_list.clear)

        industry_cond_buttons_layout.addWidget(add_industry_cond_btn)
        industry_cond_buttons_layout.addWidget(remove_industry_cond_btn)
        industry_cond_buttons_layout.addWidget(clear_industry_cond_btn)
        trading_cond_layout.addLayout(industry_cond_buttons_layout)

        # 买入条件 - 使用 QListWidget
        trading_cond_layout.addWidget(QLabel("买入条件 (可多选删除):"))
        self.buy_conditions_list = QListWidget()
        self.buy_conditions_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        # 更新默认买入条件
        self.buy_conditions_list.addItem("33信号 等于 1")
        self.buy_conditions_list.addItem("ADX 小于 50")
        self.buy_conditions_list.addItem("STDBIAS 小于 3")
        trading_cond_layout.addWidget(self.buy_conditions_list)

        # 买入条件逻辑选择
        buy_logic_layout = QHBoxLayout()
        buy_logic_layout.addWidget(QLabel("买入条件逻辑:"))
        self.buy_logic_combo = QComboBox()
        self.buy_logic_combo.addItems(["OR (任一条件满足)", "AND (所有条件都满足)"])
        self.buy_logic_combo.setCurrentIndex(1)  # 默认选择AND
        buy_logic_layout.addWidget(self.buy_logic_combo)
        buy_logic_layout.addStretch()  # 添加弹性空间
        trading_cond_layout.addLayout(buy_logic_layout)

        # 条件添加/删除按钮 - 买入 (保持不变)
        buy_cond_buttons_layout = QHBoxLayout()
        add_buy_cond_btn = QPushButton("添加买入条件")
        add_buy_cond_btn.clicked.connect(lambda: self._add_condition_dialog("buy"))
        remove_buy_cond_btn = QPushButton("删除选中买入条件")
        remove_buy_cond_btn.clicked.connect(self._remove_selected_buy_condition)
        clear_buy_cond_btn = QPushButton("清空买入条件")
        clear_buy_cond_btn.clicked.connect(self.buy_conditions_list.clear)

        buy_cond_buttons_layout.addWidget(add_buy_cond_btn)
        buy_cond_buttons_layout.addWidget(remove_buy_cond_btn)
        buy_cond_buttons_layout.addWidget(clear_buy_cond_btn)
        trading_cond_layout.addLayout(buy_cond_buttons_layout)

        # 卖出条件 - 拆分为止损和止盈两个区域
        trading_cond_layout.addWidget(QLabel("止损条件 (可多选删除):"))
        self.stop_loss_conditions_list = QListWidget()
        self.stop_loss_conditions_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        # 添加默认止损条件
        self.stop_loss_conditions_list.addItem("收盘 小于 MA30低")
        trading_cond_layout.addWidget(self.stop_loss_conditions_list)

        # 止损条件逻辑选择
        stop_loss_logic_layout = QHBoxLayout()
        stop_loss_logic_layout.addWidget(QLabel("止损条件逻辑:"))
        self.stop_loss_logic_combo = QComboBox()
        self.stop_loss_logic_combo.addItems(["OR (任一条件满足)", "AND (所有条件都满足)"])
        self.stop_loss_logic_combo.setCurrentIndex(0)  # 默认选择OR
        stop_loss_logic_layout.addWidget(self.stop_loss_logic_combo)
        stop_loss_logic_layout.addStretch()  # 添加弹性空间
        trading_cond_layout.addLayout(stop_loss_logic_layout)

        # 止损条件添加/删除按钮
        stop_loss_buttons_layout = QHBoxLayout()
        add_stop_loss_btn = QPushButton("添加止损条件")
        add_stop_loss_btn.clicked.connect(lambda: self._add_condition_dialog("stop_loss"))
        remove_stop_loss_btn = QPushButton("删除选中止损条件")
        remove_stop_loss_btn.clicked.connect(self._remove_selected_stop_loss_condition)
        clear_stop_loss_btn = QPushButton("清空止损条件")
        clear_stop_loss_btn.clicked.connect(self.stop_loss_conditions_list.clear)

        stop_loss_buttons_layout.addWidget(add_stop_loss_btn)
        stop_loss_buttons_layout.addWidget(remove_stop_loss_btn)
        stop_loss_buttons_layout.addWidget(clear_stop_loss_btn)
        trading_cond_layout.addLayout(stop_loss_buttons_layout)

        # 止盈条件区域
        trading_cond_layout.addWidget(QLabel("止盈条件 (可多选删除):"))
        self.take_profit_conditions_list = QListWidget()
        self.take_profit_conditions_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        # 添加默认止盈条件 - 使用新的指标格式
        self.take_profit_conditions_list.addItem("最大浮盈 大于 20")
        self.take_profit_conditions_list.addItem("收盘 小于 BREAKTHROUGH_MOMENTUM_STOP")
        self.take_profit_conditions_list.addItem("ADX_CHANGE 等于 0")
        trading_cond_layout.addWidget(self.take_profit_conditions_list)

        # 止盈条件逻辑选择
        take_profit_logic_layout = QHBoxLayout()
        take_profit_logic_layout.addWidget(QLabel("止盈条件逻辑:"))
        self.take_profit_logic_combo = QComboBox()
        self.take_profit_logic_combo.addItems(["OR (任一条件满足)", "AND (所有条件都满足)"])
        self.take_profit_logic_combo.setCurrentIndex(1)  # 默认选择AND
        take_profit_logic_layout.addWidget(self.take_profit_logic_combo)
        take_profit_logic_layout.addStretch()  # 添加弹性空间
        trading_cond_layout.addLayout(take_profit_logic_layout)

        # 止盈条件添加/删除按钮
        take_profit_buttons_layout = QHBoxLayout()
        add_take_profit_btn = QPushButton("添加止盈条件")
        add_take_profit_btn.clicked.connect(lambda: self._add_condition_dialog("take_profit"))
        remove_take_profit_btn = QPushButton("删除选中止盈条件")
        remove_take_profit_btn.clicked.connect(self._remove_selected_take_profit_condition)
        clear_take_profit_btn = QPushButton("清空止盈条件")
        clear_take_profit_btn.clicked.connect(self.take_profit_conditions_list.clear)

        take_profit_buttons_layout.addWidget(add_take_profit_btn)
        take_profit_buttons_layout.addWidget(remove_take_profit_btn)
        take_profit_buttons_layout.addWidget(clear_take_profit_btn)
        trading_cond_layout.addLayout(take_profit_buttons_layout)

        trading_cond_group.setLayout(trading_cond_layout)
        left_layout_col2.addWidget(trading_cond_group)  # 移动到第二列
        
        # 策略选择区域
        strategy_group = QGroupBox("策略选择")
        strategy_layout = QVBoxLayout()
        
        # 策略类型选择
        strategy_type_layout = QHBoxLayout()
        strategy_type_layout.addWidget(QLabel("策略类型:"))
        self.strategy_type_combo = QComboBox()
        self.strategy_type_combo.addItems([
            "浮盈浮亏策略 (原有策略)", 
            "保证盈利策略 (高级策略)",
            "MA30保证盈利策略",
            "启动突破+MA30策略",
            "启动突破+MA30策略(测试版1-无回撤)",
            "第三次创新高-前高买入策略",
            "第三次创新高-前高买入策略(测试版1-无回撤)",
            "第三次创新高-前高买入策略(测试版2-动量止损TEST1)",
            "第三次创新高-前高买入策略（测试版3）",
            "优化保证盈利策略 (AO+ADX优化)",
            "回踩信号策略"
        ])
        self.strategy_type_combo.setCurrentIndex(3)  # 默认选择启动突破+MA30策略
        strategy_type_layout.addWidget(self.strategy_type_combo)
        strategy_layout.addLayout(strategy_type_layout)
        
        # 简化的策略说明（压缩版本）
        strategy_description = QLabel()
        strategy_description.setWordWrap(True)
        strategy_description.setText(
            "• 浮盈浮亏: 使用止损止盈条件\n"
            "• 保证盈利: 33信号买入→计算保证盈利价格→卖出50%→跟踪止盈\n"
            "• MA30保证: 同保证盈利策略，但用MA30替代MA50\n"
            "• 启动突破+MA30: 使用启动突破信号买入"
        )
        strategy_description.setStyleSheet("QLabel { font-size: 8pt; color: #666; }")
        strategy_layout.addWidget(strategy_description)
        
        # 设置较小的高度
        strategy_group.setLayout(strategy_layout)
        strategy_group.setMaximumHeight(120)  # 限制最大高度
        left_layout_col1.addWidget(strategy_group)  # 添加到第一列
        
        # 回测参数区域（压缩版本）
        params_group = QGroupBox("回测参数")
        params_layout = QGridLayout()
        
        # 日期范围（更紧凑）
        params_layout.addWidget(QLabel("起始:"), 0, 0)
        self.start_date_edit = QLineEdit()
        self.start_date_edit.setText("2024-01-01")  
        params_layout.addWidget(self.start_date_edit, 0, 1)
        
        params_layout.addWidget(QLabel("结束:"), 0, 2)
        self.end_date_edit = QLineEdit()
        self.end_date_edit.setText(datetime.now().strftime("%Y-%m-%d"))  
        params_layout.addWidget(self.end_date_edit, 0, 3)
        
        # 资金参数（横向排列）
        params_layout.addWidget(QLabel("初始资金:"), 1, 0)
        self.initial_capital_edit = QLineEdit()
        self.initial_capital_edit.setText("10000000")  
        params_layout.addWidget(self.initial_capital_edit, 1, 1)
        
        params_layout.addWidget(QLabel("手续费(%):"), 1, 2)
        self.commission_edit = QLineEdit()
        self.commission_edit.setText("0.015")  
        params_layout.addWidget(self.commission_edit, 1, 3)
        
        # 税费参数
        params_layout.addWidget(QLabel("印花税(%):"), 2, 0)
        self.stamp_duty_edit = QLineEdit()
        self.stamp_duty_edit.setText("0.05")  
        params_layout.addWidget(self.stamp_duty_edit, 2, 1)
        
        params_layout.addWidget(QLabel("滑点(%):"), 2, 2)
        self.slippage_edit = QLineEdit()
        self.slippage_edit.setText("0.2")  
        params_layout.addWidget(self.slippage_edit, 2, 3)
        
        # 调试模式（占用一行）
        self.debug_mode_checkbox = QCheckBox("启用调试模式")
        self.debug_mode_checkbox.setToolTip("详细记录买卖信号判断过程")
        self.debug_mode_checkbox.setChecked(False)  
        params_layout.addWidget(self.debug_mode_checkbox, 3, 0, 1, 4)  # 跨四列显示
        
        params_group.setLayout(params_layout)
        params_group.setMaximumHeight(110)  # 限制最大高度
        left_layout_col1.addWidget(params_group)  # 添加到第一列
        
        # 运行按钮
        run_btn = QPushButton("运行多股票回测")
        run_btn.clicked.connect(self._run_multi_backtest)
        left_layout_col1.addWidget(run_btn)  # 添加到第一列
        
        # 导出结果按钮
        export_btn = QPushButton("导出回测结果")
        export_btn.clicked.connect(self._export_results)
        left_layout_col1.addWidget(export_btn)  # 添加到第一列
        
        # 调试信息查看按钮
        self.debug_view_btn = QPushButton("查看调试信息")
        self.debug_view_btn.clicked.connect(self._show_debug_info)
        self.debug_view_btn.setEnabled(False)  # 默认禁用，回测完成后启用
        left_layout_col1.addWidget(self.debug_view_btn)
        
        # 将两列添加到左侧面板的主布局
        left_main_layout.addWidget(left_column1)
        left_main_layout.addWidget(left_column2)
        
        # 创建右侧面板（结果显示） - 改名为 middle_panel
        middle_panel = QWidget()
        middle_layout = QVBoxLayout()
        middle_panel.setLayout(middle_layout)

        # 回测结果表格
        results_group = QGroupBox("汇总回测结果")
        results_layout = QVBoxLayout()
        
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(14)  # 增加一列用于期望收益
        self.results_table.setHorizontalHeaderLabels([
            "股票代码", "最终资产(万)", "收益率(%)", "年化收益(%)",
            "最大回撤(%)", "胜率(%)", "交易次数", "盈利次数", "平均盈利(%)",
            "平均亏损(%)", "盈亏比", "期望收益(%)", "夏普比率", "最大单笔收益(%)"
        ])
        
        # 启用表格排序功能 (但实际排序由 _handle_table_sort 控制)
        self.results_table.setSortingEnabled(True)
        # 连接表头点击信号以自定义排序行为
        self.results_table.horizontalHeader().sectionClicked.connect(
            lambda index: self._handle_table_sort(self.results_table, index)
        )
        
        results_layout.addWidget(self.results_table)
        results_group.setLayout(results_layout)
        
        # 图表区域 - 改为标签页形式
        chart_group = QGroupBox("图表分析")
        chart_layout = QVBoxLayout()
        
        # 创建标签页控件
        self.chart_tabs = QTabWidget()
        
        # 第一个标签：个股收益曲线对比
        stocks_chart_widget = QWidget()
        stocks_chart_layout = QVBoxLayout()
        
        self.fig = Figure(figsize=(8, 6))
        self.canvas = FigureCanvas(self.fig)
        
        # 添加matplotlib导航工具栏
        self.toolbar = NavigationToolbar(self.canvas, self)
        stocks_chart_layout.addWidget(self.toolbar)  # 先添加工具栏
        stocks_chart_layout.addWidget(self.canvas)   # 再添加画布
        
        stocks_chart_widget.setLayout(stocks_chart_layout)
        self.chart_tabs.addTab(stocks_chart_widget, "个股收益曲线")
        
        # 第二个标签：策略累计收益率
        strategy_chart_widget = QWidget()
        strategy_chart_layout = QVBoxLayout()
        
        self.strategy_fig = Figure(figsize=(8, 6))
        self.strategy_canvas = FigureCanvas(self.strategy_fig)
        
        # 创建工具栏容器，包含导航工具栏和放大按钮
        strategy_toolbar_container = QWidget()
        strategy_toolbar_layout = QHBoxLayout()
        strategy_toolbar_layout.setContentsMargins(0, 0, 0, 0)
        
        # 添加策略图表的导航工具栏
        self.strategy_toolbar = NavigationToolbar(self.strategy_canvas, self)
        strategy_toolbar_layout.addWidget(self.strategy_toolbar)
        
        # 添加放大按钮
        strategy_zoom_btn = QPushButton("放大")
        strategy_zoom_btn.setMaximumWidth(60)
        strategy_zoom_btn.clicked.connect(self._show_strategy_chart_popup)
        strategy_toolbar_layout.addWidget(strategy_zoom_btn)
        
        strategy_toolbar_container.setLayout(strategy_toolbar_layout)
        strategy_chart_layout.addWidget(strategy_toolbar_container)
        strategy_chart_layout.addWidget(self.strategy_canvas)
        
        strategy_chart_widget.setLayout(strategy_chart_layout)
        self.chart_tabs.addTab(strategy_chart_widget, "策略累计收益率")
        
        # 第三个标签：策略每日收益率走势
        daily_returns_chart_widget = QWidget()
        daily_returns_chart_layout = QVBoxLayout()
        
        self.daily_returns_fig = Figure(figsize=(8, 6))
        self.daily_returns_canvas = FigureCanvas(self.daily_returns_fig)
        
        # 为每日收益率图表创建工具栏
        daily_returns_toolbar = NavigationToolbar(self.daily_returns_canvas, daily_returns_chart_widget)
        daily_returns_toolbar.setMaximumHeight(40)
        
        # 添加弹窗按钮
        daily_returns_popup_btn = QPushButton("弹窗显示")
        daily_returns_popup_btn.setMaximumWidth(80)
        daily_returns_popup_btn.clicked.connect(self._show_daily_returns_chart_popup)
        
        # 创建工具栏容器
        daily_returns_toolbar_container = QWidget()
        daily_returns_toolbar_layout = QHBoxLayout()
        daily_returns_toolbar_layout.addWidget(daily_returns_toolbar)
        daily_returns_toolbar_layout.addStretch()
        daily_returns_toolbar_layout.addWidget(daily_returns_popup_btn)
        daily_returns_toolbar_layout.setContentsMargins(0, 0, 0, 0)
        daily_returns_toolbar_container.setLayout(daily_returns_toolbar_layout)
        
        daily_returns_chart_layout.addWidget(daily_returns_toolbar_container)
        daily_returns_chart_layout.addWidget(self.daily_returns_canvas)
        
        daily_returns_chart_widget.setLayout(daily_returns_chart_layout)
        self.chart_tabs.addTab(daily_returns_chart_widget, "策略每日收益率")
        
        chart_layout.addWidget(self.chart_tabs)
        chart_group.setLayout(chart_layout)
        
        # 创建中间面板的垂直拆分器 (原 right_splitter)
        middle_splitter = QSplitter(Qt.Orientation.Vertical)
        middle_splitter.addWidget(results_group)
        middle_splitter.addWidget(chart_group)

        # 设置结果表格和图表的高度比例
        total_height_middle = 1000 # 参考值
        middle_splitter.setSizes([int(total_height_middle * 0.4), int(total_height_middle * 0.6)])

        # 将中间拆分器添加到中间布局
        middle_layout.addWidget(middle_splitter)

        # 创建最右侧面板（交易明细）
        right_panel_details = QWidget()
        right_layout_details = QVBoxLayout()
        right_panel_details.setLayout(right_layout_details)

        # 添加策略回测报告组
        backtest_report_group = QGroupBox("策略回测报告")
        report_layout = QVBoxLayout()
        # 设置适当的布局边距和间距
        report_layout.setContentsMargins(5, 5, 5, 5)
        report_layout.setSpacing(5)
        
        # 创建回测报告文本框
        self.backtest_report_text = QTextEdit()
        self.backtest_report_text.setReadOnly(True)
        self.backtest_report_text.setMinimumHeight(150)  # 设置最小高度
        self.backtest_report_text.setFont(QFont("Consolas", 9))  # 使用等宽字体
        
        # 彻底移除所有边距和空白
        document = self.backtest_report_text.document()
        document.setDocumentMargin(5)  # 设置适当的文档边距
        
        # 设置适当的viewport边距
        self.backtest_report_text.setViewportMargins(2, 2, 2, 2)
        
        # 设置适当的内容边距
        self.backtest_report_text.setContentsMargins(2, 2, 2, 2)
        
        # 彻底清除所有默认样式
        self.backtest_report_text.setStyleSheet("""
            QTextEdit {
                padding: 5px;
                margin: 2px;
                border: 1px solid gray;
                background-color: white;
            }
            QTextEdit QScrollBar:vertical {
                background: #f0f0f0;
                width: 16px;
                margin: 0px;
            }
        """)
        report_layout.addWidget(self.backtest_report_text)
        
        backtest_report_group.setLayout(report_layout)
        right_layout_details.addWidget(backtest_report_group)

        # 添加交易明细表格
        trade_details_group = QGroupBox("交易明细")
        trade_details_layout = QVBoxLayout()
        self.trade_details_table = QTableWidget()
        self.trade_details_table.setColumnCount(15) # 列数增加到15（添加开盘涨幅列）
        self.trade_details_table.setHorizontalHeaderLabels([
            "股票代码", "买入日期", "卖出日期", "买入价格", "保盈天数", "清仓天数", "收益率(%)", 
            "股票涨幅(%)", "开盘涨幅(%)", "最大浮盈(%)", "交易回撤(%)", "最大本金亏损幅度(%)", "卖出比例(%)", "保证盈利价格", "交易过程"
        ]) # 添加买入价格、股票涨幅和开盘涨幅列
        self.trade_details_table.setSortingEnabled(True) # 启用排序
        self.trade_details_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.trade_details_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.trade_details_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        # 设置列宽模式为根据内容调整
        trade_header = self.trade_details_table.horizontalHeader()
        trade_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents) # 使用ResizeToContents让所有列自动调整

        # 连接表头点击信号以自定义排序行为
        self.trade_details_table.horizontalHeader().sectionClicked.connect(
            lambda index: self._handle_table_sort(self.trade_details_table, index)
        )

        # === 新增：K线查看开关 ===
        trade_controls_layout = QHBoxLayout()
        self.kline_view_checkbox = QCheckBox("启用K线查看")
        self.kline_view_checkbox.setToolTip("开启后，点击交易明细行可查看该股票的K线图")
        self.kline_view_checkbox.setChecked(False)  # 默认关闭
        trade_controls_layout.addWidget(self.kline_view_checkbox)
        trade_controls_layout.addStretch()  # 添加弹性空间
        
        trade_details_layout.addLayout(trade_controls_layout)
        trade_details_layout.addWidget(self.trade_details_table)
        trade_details_group.setLayout(trade_details_layout)
        # 将交易明细组添加到最右侧面板
        right_layout_details.addWidget(trade_details_group)

        # === 新增：导出交易明细按钮 ===
        export_trade_btn = QPushButton("导出交易明细")
        export_trade_btn.clicked.connect(self._export_trade_details)
        right_layout_details.addWidget(export_trade_btn)
        
        # === 新增：导出每日收益率按钮 ===
        export_daily_returns_btn = QPushButton("导出每日收益率")
        export_daily_returns_btn.clicked.connect(self._export_daily_returns)
        right_layout_details.addWidget(export_daily_returns_btn)
        # === 新增结束 ===

        # 设置拆分器并添加面板 - 现在是三栏
        main_splitter = QSplitter(Qt.Orientation.Horizontal) # 主水平分割器
        # left_panel 已经创建并包含 left_main_layout
        # middle_panel 已经创建并包含 results 和 chart
        # right_panel_details 已经创建并包含 trade_details

        main_splitter.addWidget(left_panel)
        main_splitter.addWidget(middle_panel) # 添加中间面板
        main_splitter.addWidget(right_panel_details) # 添加最右侧的交易明细面板
        # 设置三栏的宽度比例，例如: 20% 左侧, 40% 中间, 40% 右侧 (对应 2:4:4)
        total_width = self.width() # 获取窗口总宽度
        left_width = int(total_width * 0.2) # 20%
        middle_width = int(total_width * 0.4) # 40%
        right_width = total_width - left_width - middle_width # 剩余 40%
        main_splitter.setSizes([left_width, middle_width, right_width]) # 调整比例

        # >> 添加缺失的信号连接
        self.trade_details_table.itemSelectionChanged.connect(self._on_trade_details_selected)
        self.results_table.itemSelectionChanged.connect(self._on_table_selection_changed) # 确保汇总表的连接也存在
        
        # === 新增：为交易明细表格添加双击事件，用于K线查看 ===
        self.trade_details_table.itemDoubleClicked.connect(self._on_trade_details_double_clicked)
        # << 添加结束

        # 设置主窗口控件
        central_widget = QWidget()
        central_widget.setLayout(QHBoxLayout())
        central_widget.layout().addWidget(main_splitter) # 使用主分割器
        self.setCentralWidget(central_widget)

        # 默认选中元件行业的所有股票
        component_count = 0
        for i in range(self.stock_table.rowCount()):
            checkbox = self.stock_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                # 获取股票代码
                code_item = self.stock_table.item(i, 1)
                if code_item:
                    stock_code = code_item.text()
                    # 检查是否为元件行业
                    stock_info = self.stock_info_map.get(stock_code, {})
                    industry = stock_info.get('industry', '')
                    if '元件' in str(industry):
                        checkbox.setChecked(True)
                        component_count += 1
                    else:
                        checkbox.setChecked(False)
        
        # 提示已自动选择股票
        if component_count > 0:
            self.statusBar().showMessage(f"已默认选择元件行业 {component_count} 只股票", 3000)
        else:
            # 如果没有元件行业股票，回退到选择前15个
            max_stocks = min(15, self.stock_table.rowCount())
            for i in range(max_stocks):
                checkbox = self.stock_table.cellWidget(i, 0)
                if isinstance(checkbox, QCheckBox):
                    checkbox.setChecked(True)
            if max_stocks > 0:
                self.statusBar().showMessage(f"未找到元件行业股票，已默认选择前 {max_stocks} 个股票", 3000)
    
    def _add_condition_dialog(self, condition_type):
        """打开添加条件对话框"""
        # 根据条件类型设置对话框标题
        if condition_type == "buy":
            dialog_title = "添加买入条件"
        elif condition_type == "stop_loss":
            dialog_title = "添加止损条件"
        elif condition_type == "take_profit":
            dialog_title = "添加止盈条件"
        elif condition_type == "market":
            dialog_title = "添加总量条件"
        elif condition_type == "industry":
            dialog_title = "添加行业条件"
        else:
            dialog_title = "添加条件"
            
        dialog = QDialog(self)
        dialog.setWindowTitle(dialog_title)
        dialog.setMinimumWidth(600)  # 增加宽度以容纳新功能
        
        layout = QVBoxLayout()
        
        # 创建条件选择控件
        form_layout = QGridLayout()
        
        # 第一个指标
        form_layout.addWidget(QLabel("指标1:"), 0, 0)
        indicator1_combo = QComboBox()
        
        # 根据条件类型选择不同的指标
        if condition_type == "market":
            # 总量条件指标
            market_indicators = ["trend_liquidity_ratio_compass", "high_liquidity_stability", "trend_liquidity_ratio", "market_weekly_adx_ratio", "absolute_winter"]
            indicator1_combo.addItems(market_indicators)
        elif condition_type == "industry":
            # 行业条件指标
            industry_indicators = ["industry_durations", "industry_crowding", "industry_trend_crowding", "industry_amounts", "industry_trend_liquidity_rank"]
            indicator1_combo.addItems(industry_indicators)
        else:
            # 个股条件指标（使用股票缓存文件自动发现）
            try:
                # 优先从股票缓存文件获取所有列名
                stock_indicators = _get_available_stock_indicators()
                if stock_indicators:
                    indicator1_combo.addItems(stock_indicators)
                else:
                    # 如果获取失败，使用原有的available_indicators
                    indicator1_combo.addItems(self.available_indicators)
            except Exception as e:
                print(f"获取股票指标失败: {e}")
                # 如果出错，使用原有的available_indicators
                indicator1_combo.addItems(self.available_indicators)
        
        form_layout.addWidget(indicator1_combo, 0, 1)
        
        # 条件类型
        form_layout.addWidget(QLabel("条件:"), 1, 0)
        condition_combo = QComboBox()
        # 根据条件类型添加不同的选项
        if condition_type == "stop_loss":
            # 止损条件的选项 - 移除特殊条件，使用标准比较
            condition_combo.addItems(["大于", "小于", "等于", "大于等于", "小于等于", "交叉向上", "交叉向下", "增加", "减少", "浮亏超过"])
        elif condition_type == "take_profit":
            # 止盈条件的选项 - 移除特殊条件，使用标准比较
            condition_combo.addItems(["大于", "小于", "等于", "大于等于", "小于等于", "交叉向上", "交叉向下", "增加", "减少", "浮盈超过"])
        else:
            # 买入条件的选项（保持原有）
            condition_combo.addItems(["大于", "小于", "等于", "大于等于", "小于等于", "交叉向上", "交叉向下", "增加", "减少"])
        form_layout.addWidget(condition_combo, 1, 1)
        
        # 第二个指标或自定义值容器
        indicator2_container = QWidget()
        indicator2_container_layout = QVBoxLayout(indicator2_container)
        
        # 第二个指标或自定义值
        indicator2_layout = QHBoxLayout()
        indicator2_layout.addWidget(QLabel("指标2或数值:"))
        indicator2_combo = QComboBox()
        # 为第二个指标也使用与第一个指标相同的指标列表
        try:
            if condition_type in ["market", "industry"]:
                # 对于总量条件和行业条件，使用对应的指标列表
                if condition_type == "market":
                    second_indicators = ["trend_liquidity_ratio_compass", "high_liquidity_stability", "trend_liquidity_ratio", "market_weekly_adx_ratio", "absolute_winter"]
                else:  # industry
                    second_indicators = ["industry_durations", "industry_crowding", "industry_trend_crowding", "industry_amounts", "industry_trend_liquidity_rank"]
                indicator2_combo.addItems(["[自定义数值]"] + second_indicators)
            else:
                # 个股条件使用股票指标
                stock_indicators = _get_available_stock_indicators()
                if stock_indicators:
                    indicator2_combo.addItems(["[自定义数值]"] + stock_indicators)
                else:
                    indicator2_combo.addItems(["[自定义数值]"] + self.available_indicators)
        except Exception as e:
            print(f"设置第二个指标失败: {e}")
            indicator2_combo.addItems(["[自定义数值]"] + self.available_indicators)
        # 默认选择"[自定义数值]"
        indicator2_combo.setCurrentIndex(0)
        indicator2_layout.addWidget(indicator2_combo)
        indicator2_container_layout.addLayout(indicator2_layout)
        
        # 自定义值输入框
        custom_value_layout = QHBoxLayout()
        custom_value_label = QLabel("自定义数值:")
        custom_value_edit = QLineEdit()
        custom_value_edit.setPlaceholderText("输入数值")
        custom_value_layout.addWidget(custom_value_label)
        custom_value_layout.addWidget(custom_value_edit)
        
        # 创建自定义值输入框容器
        custom_value_widget = QWidget()
        custom_value_widget.setLayout(custom_value_layout)
        custom_value_widget.setVisible(True)
        indicator2_container_layout.addWidget(custom_value_widget)
        
        # 新增：部分卖出比例设置（仅对止损和止盈条件显示）
        sell_ratio_container = QWidget()
        sell_ratio_layout = QHBoxLayout()
        sell_ratio_label = QLabel("卖出比例(%):")
        sell_ratio_edit = QLineEdit()
        sell_ratio_edit.setText("100")  # 默认100%卖出
        sell_ratio_edit.setPlaceholderText("1-100，默认100表示全部卖出")
        sell_ratio_layout.addWidget(sell_ratio_label)
        sell_ratio_layout.addWidget(sell_ratio_edit)
        sell_ratio_container.setLayout(sell_ratio_layout)
        
        # 仅对止损和止盈条件显示卖出比例设置
        if condition_type in ["stop_loss", "take_profit"]:
            indicator2_container_layout.addWidget(sell_ratio_container)
        else:
            sell_ratio_container.setVisible(False)
        
        # 当选择自定义数值时显示输入框
        def on_indicator2_changed(index):
            custom_value_widget.setVisible(index == 0)
        
        indicator2_combo.currentIndexChanged.connect(on_indicator2_changed)
        
        # 根据条件类型更新第二个指标容器的可见性
        def update_indicator2_visibility(condition_text):
            # 对于"增加"、"减少"、"浮盈超过"、"浮亏超过"，隐藏第二个指标选择区域或强制使用数值
            if condition_text in ["增加", "减少"]:
                indicator2_container.setVisible(False)
            elif condition_text in ["浮盈超过", "浮亏超过"]:
                indicator2_container.setVisible(True)
                indicator2_combo.setCurrentIndex(0)  # 强制选择自定义数值
                indicator2_combo.setEnabled(False)   # 禁用下拉框选择
                if condition_text == "浮盈超过":
                    custom_value_label.setText("止盈百分比(%):")
                    custom_value_edit.setPlaceholderText("例如：20 表示盈利20%时止盈")
                elif condition_text == "浮亏超过":
                    custom_value_label.setText("止损百分比(%):")
                    custom_value_edit.setPlaceholderText("例如：5 表示亏损5%时止损")
            else:
                indicator2_container.setVisible(True)
                indicator2_combo.setEnabled(True)    # 恢复下拉框选择
                custom_value_label.setText("自定义数值:")
                custom_value_edit.setPlaceholderText("输入数值")
        
        condition_combo.currentTextChanged.connect(update_indicator2_visibility)
        
        layout.addLayout(form_layout)
        layout.addWidget(indicator2_container)
        
        # 提示文本
        tips_label = QLabel()
        if condition_type == "stop_loss":
            tips_label.setText("提示: 止损条件示例 (可通过'止损条件逻辑'下拉框选择OR/AND关系)\\n• 技术指标: 'MA5 小于 MA10' 或 'RSI14 小于 30'\\n• 百分比止损: '浮亏超过 5%' (亏损达5%)\\n• 最大浮盈/浮亏: '最大浮盈 大于 20' (若曾达20%浮盈); '最大浮亏 小于 -10' (若曾达-10%浮亏)\\n• 卖出比例: 设置1-100%的卖出比例，默认100%全部卖出")
        elif condition_type == "take_profit":
            tips_label.setText("提示: 止盈条件示例 (可通过'止盈条件逻辑'下拉框选择OR/AND关系)\\n• 技术指标: 'MA5 大于 MA10' 或 'RSI14 大于 70'\\n• 百分比止盈: '浮盈超过 20%' (当前浮盈达20%)\\n• 最大浮盈/浮亏: '最大浮盈 大于 25' (期间最大浮盈曾达25%); '最大浮亏 小于 -15' (减仓止盈)\\n• 卖出比例: 设置1-100%的卖出比例，默认100%全部卖出")
        elif condition_type == "market":
            tips_label.setText("提示: 总量条件示例 (市场总体环境过滤)\\n• 趋势流动性比例指南针: 'trend_liquidity_ratio_compass 大于 0.3' (趋势流动性市场导向)\\n• 高流动性稳定性: 'high_liquidity_stability 大于 0.5' (市场流动性稳定程度)\\n• 趋势流动性比例: 'trend_liquidity_ratio 大于 0.3' (趋势股流动性占比)\\n• 市场周线ADX比值: 'market_weekly_adx_ratio 大于 0.4' (全市场周线ADX均值/50)\\n• 绝对冬季指标: 'absolute_winter 等于 -1' (绝对冬季); 'absolute_winter 等于 0' (非绝对冬季)\\n• 总量条件必须全部满足才能买入，用于过滤市场总体环境")
        elif condition_type == "industry":
            tips_label.setText("提示: 行业条件示例 (行业层面过滤)\\n• 行业持续时间: 'industry_durations 大于 10' (行业高流动性持续天数)\\n• 行业拥挤度(总成交额口径): 'industry_crowding 小于 0.8' (拥挤度越高风险越大)\\n• 行业趋势拥挤度(趋势成交额口径): 'industry_trend_crowding 小于 0.8'\\n• 行业资金量(趋势成交额): 'industry_amounts 大于 1000000000' (行业当日资金流入量)\\n• 趋势流动性排名: 'industry_trend_liquidity_rank 小于 10' (排名越小越好)\\n• 行业条件必须全部满足才能买入，用于筛选优质行业")
        else:
            tips_label.setText("提示: 买入条件示例 (可通过'买入条件逻辑'下拉框选择OR/AND关系)\\n• 技术指标: 'MA5 大于 MA10' 或 'RSI14 小于 30'\\n• 自定义数值: '收盘 大于 10' 或 '成交量 大于 1000000'")
        layout.addWidget(tips_label)
        
        # 添加确认和取消按钮
        buttons_layout = QHBoxLayout()
        ok_button = QPushButton("确认")
        cancel_button = QPushButton("取消")
        
        buttons_layout.addWidget(ok_button)
        buttons_layout.addWidget(cancel_button)
        
        layout.addLayout(buttons_layout)
        
        dialog.setLayout(layout)
        
        # 连接按钮信号
        cancel_button.clicked.connect(dialog.reject)
        ok_button.clicked.connect(lambda: self._add_condition_confirmed(
            dialog,
            condition_type,
            indicator1_combo.currentText(),
            condition_combo.currentText(),
            indicator2_combo.currentText(),
            custom_value_edit.text(),
            sell_ratio_edit.text() if condition_type in ["stop_loss", "take_profit"] else "100"
        ))
        
        dialog.exec()
    
    def _add_condition_confirmed(self, dialog, condition_type, indicator1, condition_type_text, indicator2_or_custom, custom_value, sell_ratio="100"):
        """确认添加条件"""
        # 验证卖出比例（仅对止损和止盈条件）
        if condition_type in ["stop_loss", "take_profit"]:
            try:
                ratio_value = float(sell_ratio)
                if ratio_value <= 0 or ratio_value > 100:
                    QMessageBox.warning(dialog, "添加条件", "卖出比例必须在1-100之间")
                    return
            except ValueError:
                QMessageBox.warning(dialog, "添加条件", "请输入有效的卖出比例数值")
                return
        
        # 对于"增加"和"减少"条件，不需要第二个指标
        if condition_type_text in ["增加", "减少"]:
            condition_str = f"{indicator1} {condition_type_text}"
        # 对于浮盈浮亏条件，使用特殊格式
        elif condition_type_text in ["浮盈超过", "浮亏超过"]:
            if not custom_value:
                QMessageBox.warning(dialog, "添加条件", f"请输入{condition_type_text}的百分比数值")
                return
            try:
                # 验证输入的是有效数字
                float(custom_value)
                # 如果是止损或止盈条件且不是100%卖出，添加卖出比例信息
                if condition_type in ["stop_loss", "take_profit"] and float(sell_ratio) != 100:
                    condition_str = f"{condition_type_text} {custom_value}% (卖出{sell_ratio}%)"
                else:
                    condition_str = f"{condition_type_text} {custom_value}%"
            except ValueError:
                QMessageBox.warning(dialog, "添加条件", "请输入有效的百分比数值")
                return
        else:
            # 如果选择了自定义数值但没有输入，则提示错误
            if indicator2_or_custom == "[自定义数值]" and not custom_value:
                QMessageBox.warning(dialog, "添加条件", "请输入自定义数值")
                return
            
            # 构建条件字符串
            if indicator2_or_custom == "[自定义数值]":
                # 如果是止损或止盈条件且不是100%卖出，添加卖出比例信息
                if condition_type in ["stop_loss", "take_profit"] and float(sell_ratio) != 100:
                    condition_str = f"{indicator1} {condition_type_text} {custom_value} (卖出{sell_ratio}%)"
                else:
                    condition_str = f"{indicator1} {condition_type_text} {custom_value}"
            else:
                # 如果是止损或止盈条件且不是100%卖出，添加卖出比例信息
                if condition_type in ["stop_loss", "take_profit"] and float(sell_ratio) != 100:
                    condition_str = f"{indicator1} {condition_type_text} {indicator2_or_custom} (卖出{sell_ratio}%)"
                else:
                    condition_str = f"{indicator1} {condition_type_text} {indicator2_or_custom}"
        
        # 添加到相应的条件列表
        if condition_type == "buy":
            self.buy_conditions_list.addItem(condition_str)
        elif condition_type == "stop_loss":
            self.stop_loss_conditions_list.addItem(condition_str)
        elif condition_type == "take_profit":
            self.take_profit_conditions_list.addItem(condition_str)
        elif condition_type == "market":
            self.market_conditions_list.addItem(condition_str)
        elif condition_type == "industry":
            self.industry_conditions_list.addItem(condition_str)
        else:
            # 向后兼容，如果是旧的"sell"类型，添加到止损条件
            self.stop_loss_conditions_list.addItem(condition_str)
            
        dialog.accept()
    
    def _remove_selected_buy_condition(self):
        """删除选中的买入条件"""
        selected_items = self.buy_conditions_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先在列表中选择要删除的买入条件。")
            return
        
        for item in selected_items:
            row = self.buy_conditions_list.row(item)
            self.buy_conditions_list.takeItem(row)
            
        self.statusBar().showMessage(f"已删除 {len(selected_items)} 个买入条件", 3000)
    
    def _remove_selected_sell_condition(self):
        """删除选中的卖出条件"""
        selected_items = self.sell_conditions_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先在列表中选择要删除的卖出条件。")
            return
        
        for item in selected_items:
            row = self.sell_conditions_list.row(item)
            self.sell_conditions_list.takeItem(row)
            
        self.statusBar().showMessage(f"已删除 {len(selected_items)} 个卖出条件", 3000)
    
    def _remove_selected_stop_loss_condition(self):
        """删除选中的止损条件"""
        selected_items = self.stop_loss_conditions_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先在列表中选择要删除的止损条件。")
            return
        
        for item in selected_items:
            row = self.stop_loss_conditions_list.row(item)
            self.stop_loss_conditions_list.takeItem(row)
            
        self.statusBar().showMessage(f"已删除 {len(selected_items)} 个止损条件", 3000)
    
    def _remove_selected_take_profit_condition(self):
        """删除选中的止盈条件"""
        selected_items = self.take_profit_conditions_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先在列表中选择要删除的止盈条件。")
            return
        
        for item in selected_items:
            row = self.take_profit_conditions_list.row(item)
            self.take_profit_conditions_list.takeItem(row)
            
        self.statusBar().showMessage(f"已删除 {len(selected_items)} 个止盈条件", 3000)
    
    def _remove_selected_market_condition(self):
        """删除选中的总量条件"""
        selected_items = self.market_conditions_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先在列表中选择要删除的总量条件。")
            return
        
        for item in selected_items:
            row = self.market_conditions_list.row(item)
            self.market_conditions_list.takeItem(row)
            
        self.statusBar().showMessage(f"已删除 {len(selected_items)} 个总量条件", 3000)
    
    def _remove_selected_industry_condition(self):
        """删除选中的行业条件"""
        selected_items = self.industry_conditions_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先在列表中选择要删除的行业条件。")
            return
        
        for item in selected_items:
            row = self.industry_conditions_list.row(item)
            self.industry_conditions_list.takeItem(row)
            
        self.statusBar().showMessage(f"已删除 {len(selected_items)} 个行业条件", 3000)
    
    def _select_all_stocks(self):
        """全选所有股票"""
        for i in range(self.stock_table.rowCount()):
            checkbox = self.stock_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(True)
    
    def _deselect_all_stocks(self):
        """取消选择所有股票"""
        for i in range(self.stock_table.rowCount()):
            checkbox = self.stock_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                checkbox.setChecked(False)
    
    def _filter_stocks(self):
        """根据搜索文本过滤股票列表"""
        search_text = self.search_edit.text().lower()
        
        # 先保存当前选中状态
        checked_states = {}
        for i in range(self.stock_table.rowCount()):
            checkbox = self.stock_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                stock_item = self.stock_table.item(i, 1)  # 代码列
                if stock_item:
                    stock_code = stock_item.text()
                    checked_states[stock_code] = checkbox.isChecked()
        
        # 首先获取当前行业筛选的股票列表
        selected_items = self.industry_list_widget.selectedItems()
        
        # 如果没有选中任何行业，或选中了"全部行业"
        if not selected_items or any(item.text() == "全部行业" for item in selected_items):
            base_stocks = self.available_stocks
        else:
            # 根据选中的行业获取股票列表
            selected_industries = []
            for item in selected_items:
                text = item.text()
                if text != "全部行业":
                    industry_name = text.split(' (')[0]
                    selected_industries.append(industry_name)
            
            base_stocks = []
            for stock_code in self.available_stocks:
                stock_industry = self.stock_info_map.get(stock_code, {}).get('industry', '')
                if stock_industry in selected_industries:
                    base_stocks.append(stock_code)
        
        # 如果搜索文本为空，显示基础股票列表
        if not search_text:
            self._populate_stock_table_with_states(base_stocks, checked_states)
        else:
            # 在基础股票列表中进行搜索过滤
            filtered_stocks = []
            for stock_code in base_stocks:
                stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
                stock_industry = self.stock_info_map.get(stock_code, {}).get('industry', '')
                
                # 如果代码、名称或行业中包含搜索文本，则添加到过滤结果
                if (search_text in stock_code.lower() or 
                    search_text in stock_name.lower() or 
                    search_text in stock_industry.lower()):
                    filtered_stocks.append(stock_code)
            
            self._populate_stock_table_with_states(filtered_stocks, checked_states)

    def _populate_stock_table_with_states(self, stocks, checked_states):
        """填充股票表格并保持复选状态"""
        self.stock_table.setRowCount(0)
        self.stock_table.setRowCount(len(stocks))
        
        for i, stock_code in enumerate(stocks):
            # 创建复选框并恢复之前的状态
            checkbox = QCheckBox()
            checkbox.setChecked(checked_states.get(stock_code, False))
            
            # 获取股票名称
            stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
            
            # 设置单元格内容
            self.stock_table.setCellWidget(i, 0, checkbox)
            self.stock_table.setItem(i, 1, QTableWidgetItem(stock_code))
            self.stock_table.setItem(i, 2, QTableWidgetItem(str(stock_name)))
    
    def _run_multi_backtest(self):
        """执行多股票回测 (优化版本)"""
        try:
            print("[INFO] === 开始执行多股票回测 ===")
            # --- 获取选中股票和参数 (与之前类似) ---
            self.selected_stocks = []
            for i in range(self.stock_table.rowCount()):
                checkbox = self.stock_table.cellWidget(i, 0)
                if isinstance(checkbox, QCheckBox) and checkbox.isChecked():
                    stock_code_item = self.stock_table.item(i, 1) # 获取代码单元格
                    if stock_code_item: # 确保单元格存在
                         stock_code = stock_code_item.text()
                         self.selected_stocks.append(stock_code)

            if not self.selected_stocks:
                QMessageBox.warning(self, "多股票回测", "请至少选择一个股票进行回测")
                return

            logger.info(f"选中的股票 ({len(self.selected_stocks)}): {self.selected_stocks[:10]}...") # 只记录前10个

            # 获取回测参数 (验证逻辑不变)
            try:
                start_date_str = self.start_date_edit.text().strip()
                end_date_str = self.end_date_edit.text().strip()
                start_date = pd.to_datetime(start_date_str)
                end_date = pd.to_datetime(end_date_str)
                if start_date >= end_date:
                    QMessageBox.warning(self, "多股票回测", "起始日期必须早于结束日期"); return
            except ValueError:
                QMessageBox.warning(self, "多股票回测", "请输入有效的日期格式 (YYYY-MM-DD)"); return

            try: initial_capital = float(self.initial_capital_edit.text().strip()); assert initial_capital > 0
            except (ValueError, AssertionError): QMessageBox.warning(self, "多股票回测", "请输入有效的正数初始资金"); return
            try: commission_rate = float(self.commission_edit.text().strip()) / 100; assert commission_rate >= 0
            except (ValueError, AssertionError): QMessageBox.warning(self, "多股票回测", "请输入有效的非负手续费率"); return
            try: stamp_duty_rate = float(self.stamp_duty_edit.text().strip()) / 100; assert stamp_duty_rate >= 0
            except (ValueError, AssertionError): QMessageBox.warning(self, "多股票回测", "请输入有效的非负印花税率"); return
            try: slippage = float(self.slippage_edit.text().strip()) / 100; assert slippage >= 0
            except (ValueError, AssertionError): QMessageBox.warning(self, "多股票回测", "请输入有效的非负滑点"); return

            # 获取调试模式设置
            debug_mode_enabled = self.debug_mode_checkbox.isChecked()
            if debug_mode_enabled:
                print("[INFO] 调试模式已启用，将记录详细的买卖信号判断过程")
                print("[INFO] 由于并行处理限制，详细调试信息将输出到控制台")
                print("[INFO] 您可以查看控制台输出了解每日信号判断过程")
                self.debugger_manager.set_debug_mode(True)
            else:
                self.debugger_manager.set_debug_mode(False)

            # --- 解析买入和卖出条件 (重要：解析为结构化数据) ---
            # 解析总量条件
            market_conditions_parsed = []
            for i in range(self.market_conditions_list.count()):
                item = self.market_conditions_list.item(i)
                if item:
                    condition_line = item.text()
                    indicator1, condition, indicator2, use_value, value, sell_ratio = self._parse_single_condition(condition_line)
                    market_conditions_parsed.append({
                        'indicator1': indicator1, 'condition': condition,
                        'indicator2': indicator2, 'use_value': use_value, 'value': value, 'sell_ratio': sell_ratio
                    })

            # 解析行业条件
            industry_conditions_parsed = []
            for i in range(self.industry_conditions_list.count()):
                item = self.industry_conditions_list.item(i)
                if item:
                    condition_line = item.text()
                    indicator1, condition, indicator2, use_value, value, sell_ratio = self._parse_single_condition(condition_line)
                    industry_conditions_parsed.append({
                        'indicator1': indicator1, 'condition': condition,
                        'indicator2': indicator2, 'use_value': use_value, 'value': value, 'sell_ratio': sell_ratio
                    })

            buy_conditions_parsed = []
            for i in range(self.buy_conditions_list.count()):
                item = self.buy_conditions_list.item(i)
                if item:
                    condition_line = item.text()
                    indicator1, condition, indicator2, use_value, value, sell_ratio = self._parse_single_condition(condition_line)
                    buy_conditions_parsed.append({
                        'indicator1': indicator1, 'condition': condition,
                        'indicator2': indicator2, 'use_value': use_value, 'value': value, 'sell_ratio': sell_ratio
                    })

            # 获取买入条件逻辑
            buy_logic = "OR" if "OR" in self.buy_logic_combo.currentText() else "AND"

            # 解析止损条件
            stop_loss_conditions_parsed = []
            for i in range(self.stop_loss_conditions_list.count()):
                item = self.stop_loss_conditions_list.item(i)
                if item:
                    condition_line = item.text()
                    indicator1, condition, indicator2, use_value, value, sell_ratio = self._parse_single_condition(condition_line)
                    stop_loss_conditions_parsed.append({
                        'indicator1': indicator1, 'condition': condition,
                        'use_value': use_value, 'indicator2': indicator2, 'value': value, 'sell_ratio': sell_ratio
                    })

            # 获取止损条件逻辑
            stop_loss_logic = "OR" if "OR" in self.stop_loss_logic_combo.currentText() else "AND"

            # 解析止盈条件
            take_profit_conditions_parsed = []
            for i in range(self.take_profit_conditions_list.count()):
                item = self.take_profit_conditions_list.item(i)
                if item:
                    condition_line = item.text()
                    indicator1, condition, indicator2, use_value, value, sell_ratio = self._parse_single_condition(condition_line)
                    take_profit_conditions_parsed.append({
                        'indicator1': indicator1, 'condition': condition,
                        'use_value': use_value, 'indicator2': indicator2, 'value': value, 'sell_ratio': sell_ratio
                    })

            # 获取止盈条件逻辑
            take_profit_logic = "OR" if "OR" in self.take_profit_logic_combo.currentText() else "AND"

            # 获取策略类型
            strategy_text = self.strategy_type_combo.currentText()
            if "优化保证盈利策略" in strategy_text:
                strategy_type = "optimized_strategy"
            elif "回踩信号策略" in strategy_text:
                strategy_type = "pullback_signal_strategy"
            elif "启动突破+MA30策略(测试版1-无回撤)" in strategy_text:
                strategy_type = "startup_ma30_test1_strategy"
            elif "第三次创新高-前高买入策略（测试版3）" in strategy_text:
                strategy_type = "third_high_test3_strategy"
            elif "第三次创新高-前高买入策略(测试版2-动量止损TEST1)" in strategy_text:
                strategy_type = "third_high_test2_strategy"
            elif "第三次创新高-前高买入策略(测试版1-无回撤)" in strategy_text:
                strategy_type = "third_high_test1_strategy"
            elif "第三次创新高-前高买入策略" in strategy_text:
                strategy_type = "third_high_previous_peak_strategy"
            elif "启动突破+MA30策略" in strategy_text:
                strategy_type = "startup_ma30_strategy"
            elif "MA30保证盈利策略" in strategy_text:
                strategy_type = "ma30_strategy"
            elif "保证盈利策略" in strategy_text:
                strategy_type = "advanced_strategy"
            else:
                strategy_type = "floating_pnl"

            # 合并止损和止盈条件为完整的卖出条件列表
            sell_conditions_parsed = stop_loss_conditions_parsed + take_profit_conditions_parsed
            sell_combine_method = "OR (任一条件满足)" # 固定为 OR 逻辑

            # 对于高级策略、MA30策略、启动突破+MA30策略和优化策略，只需要买入条件
            if strategy_type in ["advanced_strategy", "ma30_strategy", "startup_ma30_strategy", "startup_ma30_test1_strategy", "third_high_previous_peak_strategy", "third_high_test1_strategy", "third_high_test2_strategy", "optimized_strategy", "pullback_signal_strategy"]:
                if not buy_conditions_parsed:
                    QMessageBox.warning(self, "多股票回测", "请输入有效的买入条件")
                    return
            else:
                # 对于原有策略，需要买入和卖出条件
                if not buy_conditions_parsed or not sell_conditions_parsed:
                    QMessageBox.warning(self, "多股票回测", "请输入有效的买入条件和卖出条件（止损或止盈）")
                    return

            # --- 设置进度对话框 ---
            num_stocks = len(self.selected_stocks)
            self.progress_dialog = QProgressDialog(f"准备并行回测 {num_stocks} 只股票...", "取消", 0, num_stocks, self)
            self.progress_dialog.setWindowTitle("多股票回测进度")
            self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
            self.progress_dialog.setMinimumDuration(0) # 立即显示
            self.progress_dialog.setValue(0)
            self.progress_dialog.show()
            QApplication.processEvents() # 确保对话框显示

            # --- 准备并行任务参数 ---
            tasks_params = []
            for stock_code in self.selected_stocks:
                params = {
                    'stock_code': stock_code,
                    'start_date_str': start_date_str,
                    'end_date_str': end_date_str,
                    'market_conditions': market_conditions_parsed, # 新增：总量条件
                    'industry_conditions': industry_conditions_parsed, # 新增：行业条件
                    'buy_conditions': buy_conditions_parsed, # 传递解析后的条件
                    'buy_logic': buy_logic, # 新增：买入条件逻辑
                    'stop_loss_conditions': stop_loss_conditions_parsed, # 新增：止损条件
                    'stop_loss_logic': stop_loss_logic, # 新增：止损条件逻辑
                    'take_profit_conditions': take_profit_conditions_parsed, # 新增：止盈条件
                    'take_profit_logic': take_profit_logic, # 新增：止盈条件逻辑
                    'sell_conditions': sell_conditions_parsed, # 传递解析后的条件
                    'sell_combine_method': sell_combine_method,
                    'strategy_type': strategy_type, # 新增：策略类型
                    'initial_capital': initial_capital,
                    'commission_rate': commission_rate,
                    'slippage': slippage,
                    'stamp_duty_rate': stamp_duty_rate,
                    'data_dir': self.data_dir, # 传递数据目录
                    'debug_mode_enabled': debug_mode_enabled # 新增：调试模式设置
                }
                tasks_params.append(params)

            # --- 执行并行回测 (优化版本) ---
            self.multi_results = {}
            futures = []
            completed_count = 0
            # 建议限制进程数，例如 os.cpu_count() 或更少
            max_workers = min(os.cpu_count(), 16)  # 限制最大进程数
            logger.info(f"启动 ProcessPoolExecutor，最多使用 {max_workers} 个进程")

            # 性能优化：批量更新UI，减少频繁重绘
            last_ui_update_time = datetime.now()
            ui_update_interval = timedelta(seconds=2)  # 每2秒更新一次UI
            batch_results = {}  # 批量存储结果
            
            # 使用 try...finally 确保 executor 关闭
            print(f"[INFO] 创建并行处理器，最大工作进程数: {max_workers}")
            print(f"[INFO] 准备提交 {len(tasks_params)} 个回测任务")
            user_canceled = False  # 跟踪是否真的被用户取消
            executor = concurrent.futures.ProcessPoolExecutor(max_workers=max_workers)
            try:
                 # 提交所有任务
                 for i, params in enumerate(tasks_params):
                     future = executor.submit(_run_single_stock_backtest_task, params)
                     futures.append(future)
                 print(f"[INFO] 已提交 {len(futures)} 个任务到并行处理器")

                 # 处理已完成的任务
                 for future in concurrent.futures.as_completed(futures):
                     if self.progress_dialog.wasCanceled():
                         logger.warning("用户取消了回测，正在尝试取消剩余任务...")
                         user_canceled = True  # 标记为真的被用户取消
                         # 尝试取消未开始的任务 (效果有限)
                         for f in futures:
                             if not f.done():
                                 f.cancel()
                         break # 退出处理循环

                     try:
                         stock_code, result_or_error = future.result()
                         if isinstance(result_or_error, dict): # 成功
                             batch_results[stock_code] = result_or_error
                             
                             # 收集调试器数据（如果有）
                             if 'debug_data' in result_or_error:
                                 debug_data = result_or_error['debug_data']
                                 print(f"[DEBUG] {stock_code}: 主进程收到调试数据，记录数={len(debug_data['debug_records'])}")
                                 debugger = self.debugger_manager.get_debugger(stock_code)
                                 debugger.enable_debug = debug_data['enable_debug']
                                 debugger.daily_records = debug_data['daily_records']
                                 debugger.debug_records = debug_data['debug_records']
                             else:
                                 print(f"[DEBUG] {stock_code}: 主进程未收到调试数据")
                                 
                             logger.info(f"股票 {stock_code} 回测完成 (并行)")
                         else: # 失败，记录错误
                             logger.error(f"股票 {stock_code} 回测失败 (并行): {result_or_error}")
                     except Exception as e:
                         # 获取原始任务的股票代码比较困难，记录通用错误
                         logger.error(f"处理并行回测结果时出错: {e}", exc_info=True)

                     completed_count += 1
                     
                     # 优化：只在需要时更新UI
                     current_time = datetime.now()
                     should_update_ui = (
                         current_time - last_ui_update_time > ui_update_interval or 
                         completed_count == num_stocks or  # 最后一个任务
                         completed_count % 20 == 0  # 每20个股票更新一次
                     )
                     
                     if should_update_ui:
                         # 批量更新结果
                         self.multi_results.update(batch_results)
                         batch_results.clear()
                         
                         # 更新UI
                         self.progress_dialog.setValue(completed_count)
                         self.progress_dialog.setLabelText(f"已完成 {completed_count}/{num_stocks} (成功: {len(self.multi_results)})...")
                         QApplication.processEvents() # 减少UI更新频率
                         last_ui_update_time = current_time

            finally:
                 # 确保剩余结果被添加
                 self.multi_results.update(batch_results)
                 logger.info("关闭 ProcessPoolExecutor...")
                 executor.shutdown(wait=False) # 不必等待所有任务完成，如果取消了的话

            # --- 回测完成，处理结果 ---
            print("[INFO] === 并行回测执行完毕，开始处理结果 ===")
            self.progress_dialog.setValue(num_stocks) # 确保进度条满
            self.progress_dialog.close()

            if user_canceled:
                 print("[INFO] 检测到用户主动取消回测，提前返回")
                 self.statusBar().showMessage("回测已取消", 3000)
                 logger.info("回测被用户取消，结果可能不完整")
                 # 即使取消，也尝试更新一下已有的结果
                 if self.multi_results:
                      # 优化：延迟UI更新，避免在取消状态下重绘大量数据
                      self._update_results_table_optimized()
                      self._draw_comparison_chart_optimized()
                      self._draw_strategy_cumulative_return_chart()  # 绘制策略累计收益率图表
                      self._draw_daily_returns_chart()  # 绘制每日收益率走势图表
                      self._update_trade_details_table()
                      self._update_backtest_report()  # 更新策略回测报告
                 return # 取消后直接返回
            
            print("[INFO] 进度对话框正常完成，继续处理结果")

            # 优化：使用优化版本的UI更新函数
            self._update_results_table_optimized()
            self._draw_comparison_chart_optimized()
            self._draw_strategy_cumulative_return_chart()  # 绘制策略累计收益率图表
            self._draw_daily_returns_chart()  # 绘制每日收益率走势图表
            self._update_trade_details_table()
            self._update_backtest_report()  # 更新策略回测报告

            # 显示完成消息
            print("[INFO] === 回测处理完成，开始统计结果 ===")
            successful_count = len(self.multi_results)
            total_submitted = len(tasks_params) # 使用提交的任务数
            failed_count = total_submitted - successful_count
            print(f"[INFO] 成功: {successful_count}, 失败: {failed_count}, 总计: {total_submitted}")
            
            # 计算条件数量用于状态显示
            buy_count = len(buy_conditions_parsed)
            stop_loss_count = len(stop_loss_conditions_parsed)
            take_profit_count = len(take_profit_conditions_parsed)
            
            status_msg = f"并行回测完成: 成功 {successful_count}, 失败 {failed_count} (共 {total_submitted}) | " \
                        f"买入条件: {buy_count} ({buy_logic}), 止损条件: {stop_loss_count} ({stop_loss_logic}), 止盈条件: {take_profit_count} ({take_profit_logic})"
            self.statusBar().showMessage(status_msg, 5000)
            logger.info(status_msg)
            
            # 启用调试信息查看按钮（回测完成后总是启用，点击时会检查是否有调试数据）
            if hasattr(self, 'debug_view_btn'):
                self.debug_view_btn.setEnabled(True)
                if hasattr(self, 'debug_mode_checkbox') and self.debug_mode_checkbox.isChecked():
                    print("[INFO] 调试信息查看功能已启用（调试模式开启）")
                    print("[INFO] 正在自动弹出调试信息窗口...")
                    # 调试模式开启时，自动弹出调试信息窗口
                    self._show_debug_info()
                    print("[INFO] 自动弹出调试信息窗口完成")
                else:
                    print("[INFO] 调试信息查看按钮已启用（点击将显示相关说明）")

        except Exception as e:
            # 主流程中的异常
            error_msg = f"执行多股票并行回测时主流程出错: {str(e)}"
            logger.error(error_msg, exc_info=True)
            traceback.print_exc()
            if hasattr(self, 'progress_dialog') and self.progress_dialog.isVisible():
                self.progress_dialog.close()
            QMessageBox.critical(self, "多股票回测错误", error_msg)

    def _update_results_table_optimized(self):
        """优化版本的结果表格更新"""
        try:
            if not self.multi_results:
                logger.warning("更新结果表：没有有效的回测结果")
                return

            # 先禁用信号，避免频繁触发事件
            self.results_table.blockSignals(True)
            self.results_table.setSortingEnabled(False)
            
            try:
                self.table_stock_map = {}
                all_results = []
                for stock_code, result in self.multi_results.items():
                    total_return = result.get('total_return', 0)
                    all_results.append((stock_code, result, total_return))

                self.results_table.setRowCount(len(all_results))

                # 批量填充表格，减少单元格操作
                for row, (stock_code, result, _) in enumerate(all_results):
                    final_portfolio = result.get('final_portfolio', 0)
                    total_return = result.get('total_return', 0)
                    annual_return = result.get('annual_return', 0)
                    max_drawdown = result.get('max_drawdown', 0)
                    win_rate = result.get('win_rate', 0)
                    total_trades = result.get('total_trades', 0)
                    winning_trades = result.get('winning_trades', 0)
                    sharpe_ratio = result.get('sharpe_ratio', 0)

                    trade_stats = result.get('trade_stats', {})
                    avg_profit = trade_stats.get('avg_profit', 0)
                    avg_loss = trade_stats.get('avg_loss', 0)
                    profit_loss_ratio = trade_stats.get('profit_loss_ratio', 0)

                    stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
                    stock_display = f"{stock_code} - {stock_name}" if stock_name else stock_code

                    # 获取最大单笔收益数据
                    max_profit = trade_stats.get('max_profit', 0)
                    try:
                        max_profit = float(max_profit)
                    except (ValueError, TypeError):
                        max_profit = 0.0

                    # 简化单元格创建，减少对象创建开销
                    items = [
                        (0, stock_display, stock_code),
                        (1, f"{final_portfolio/10000.0:.2f}", final_portfolio/10000.0),
                        (2, f"{total_return*100:.2f}", total_return*100),
                        (3, f"{annual_return*100:.2f}", annual_return*100),
                        (4, f"{max_drawdown*100:.2f}", max_drawdown*100),
                        (5, f"{win_rate*100:.2f}", win_rate*100),
                        (6, f"{int(total_trades)}", total_trades),
                        (7, f"{int(winning_trades)}", winning_trades),
                        (8, f"{avg_profit*100:.2f}", avg_profit*100),
                        (9, f"{avg_loss*100:.2f}", avg_loss*100),
                        (10, f"{profit_loss_ratio:.2f}", profit_loss_ratio),
                        (11, f"{sharpe_ratio:.2f}", sharpe_ratio),
                        (12, f"{max_profit*100:.2f}", max_profit*100),
                    ]
                    
                    for col, text, sort_value in items:
                        if col == 0:
                            item = QTableWidgetItem(text)
                            item.setData(Qt.ItemDataRole.UserRole, sort_value)
                        else:
                            item = NumericTableItem(sort_value, text)
                        self.results_table.setItem(row, col, item)

                    # 简化颜色设置（收益率列是第2列，索引2）
                    if total_return > 0:
                        self.results_table.item(row, 0).setForeground(QColor('red'))
                        self.results_table.item(row, 2).setForeground(QColor('red'))
                    elif total_return < 0:
                        self.results_table.item(row, 0).setForeground(QColor('green'))
                        self.results_table.item(row, 2).setForeground(QColor('green'))

                    self.table_stock_map[row] = stock_code

                # 只在最后调整列宽
                self.results_table.resizeColumnsToContents()
                
            finally:
                # 恢复信号和排序
                self.results_table.setSortingEnabled(True)
                self.results_table.blockSignals(False)
                
                # 重新连接选择信号
                try:
                    self.results_table.itemSelectionChanged.disconnect(self._on_table_selection_changed)
                except TypeError:
                    pass
                self.results_table.itemSelectionChanged.connect(self._on_table_selection_changed)

        except Exception as e:
            logger.error(f"优化版更新结果表格时出错: {str(e)}", exc_info=True)

    def _draw_comparison_chart_optimized(self):
        """优化版本的图表绘制"""
        try:
            if not self.multi_results:
                return
            
            # 限制同时显示的曲线数量，避免性能问题
            max_curves = 50  # 最多显示50条曲线
            if len(self.multi_results) > max_curves:
                # 按收益率排序，显示最好和最差的股票（包括亏损股票）
                sorted_results = sorted(self.multi_results.items(), 
                                      key=lambda x: x[1].get('total_return', 0), reverse=True)
                # 取前25名盈利股票和后25名亏损股票
                top_performers = sorted_results[:max_curves//2]
                bottom_performers = sorted_results[-(max_curves//2):]
                display_results = dict(top_performers + bottom_performers)
                logger.info(f"图表显示限制：显示收益率前{max_curves//2}名和后{max_curves//2}名股票（包括亏损股票）")
            else:
                display_results = self.multi_results
            
            # 清空图表
            self.fig.clear()
            
            # 创建图表
            chart_ax = self.fig.add_subplot(111)
            
            # 存储曲线与股票代码的映射关系
            self.line_stock_map = {}
            self.original_chart_data = {}
            self.selected_stock_code = None
            self.annotation = None
            
            # 优化：预先计算所有需要的数据，减少重复计算
            all_dates_set = set()
            chart_data = {}
            
            # 第一步：预处理所有数据
            for stock_code, result in display_results.items():
                if 'equity_curve' not in result:
                    continue
                    
                equity_curve = result['equity_curve']
                
                try:
                    # 简化数据提取逻辑
                    if isinstance(equity_curve, pd.DataFrame):
                        if isinstance(equity_curve.index, pd.DatetimeIndex):
                            dates = equity_curve.index
                            values = equity_curve.get('portfolio_value', equity_curve.iloc[:, 0]).values
                        else:
                            continue
                    else:
                        continue
                    
                    if len(dates) == 0 or len(values) == 0:
                        continue
                    
                    # 归一化处理
                    initial_value = float(values[0]) if values[0] != 0 else 1.0
                    normalized_values = [float(v) / initial_value for v in values]
                    
                    chart_data[stock_code] = {
                        'dates': dates.tolist(),
                        'values': normalized_values,
                        'return': result.get('total_return', 0) * 100
                    }
                    
                    all_dates_set.update(dates)
                    
                except Exception as e:
                    logger.warning(f"处理股票 {stock_code} 数据时出错: {e}")
                    continue
            
            if not chart_data:
                logger.warning("没有有效的图表数据")
                return
            
            # 创建统一的日期索引
            all_dates = sorted(list(all_dates_set))
            date_to_index = {date: i for i, date in enumerate(all_dates)}
            
            # 第二步：批量绘制曲线
            for stock_code, data in chart_data.items():
                try:
                    x_values = [date_to_index[date] for date in data['dates']]
                    stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
                    
                    # 简化标签
                    label = f"{stock_code} ({data['return']:.1f}%)"
                    
                    line, = chart_ax.plot(x_values, data['values'], picker=5, label=label, linewidth=1)
                    
                    # 存储映射关系
                    self.line_stock_map[line] = {
                        'code': stock_code,
                        'name': stock_name,
                        'return': data['return'],
                        'dates': data['dates'],
                        'values': data['values'],
                        'x_values': x_values
                    }
                    
                    self.original_chart_data[stock_code] = self.line_stock_map[line].copy()
                    self.original_chart_data[stock_code]['color'] = line.get_color()
                    
                except Exception as e:
                    logger.warning(f"绘制股票 {stock_code} 曲线时出错: {e}")
                    continue
            
            # 添加基准线和格式化
            chart_ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
            chart_ax.set_title(f'多股票回测收益对比 (显示前{len(chart_data)}只股票)')
            chart_ax.set_xlabel('日期')
            chart_ax.set_ylabel('归一化收益')
            chart_ax.grid(True, alpha=0.3)
            
            # 简化日期格式化
            from matplotlib.ticker import FuncFormatter
            
            def date_formatter(x, pos):
                idx = int(round(x))
                if 0 <= idx < len(all_dates):
                    return all_dates[idx].strftime('%Y-%m-%d')
                return ''
            
            chart_ax.xaxis.set_major_formatter(FuncFormatter(date_formatter))
            
            # 减少刻度数量，提高性能
            total_days = len(all_dates)
            if total_days > 100:
                chart_ax.locator_params(axis='x', nbins=10)
            
            # 保存ax引用，以便后续调用
            self.chart_ax = chart_ax
            
            # 添加信息显示的文本标签
            self.info_text = chart_ax.text(0.02, 0.98, '', transform=chart_ax.transAxes,
                                    verticalalignment='top', bbox=dict(boxstyle='round', 
                                    facecolor='wheat', alpha=0.5))
            self.info_text.set_visible(False)
            
            # 连接点击事件
            self.fig.canvas.mpl_connect('pick_event', self._on_pick)
            
            # 刷新画布
            self.canvas.draw_idle()  # 使用draw_idle而不是draw，提高性能
            
        except Exception as e:
            logger.error(f"优化版绘制图表时出错: {str(e)}", exc_info=True)
    
    def _show_strategy_chart_popup(self):
        """显示策略累计收益率图表弹窗"""
        try:
            # 获取数据
            dates, cumulative_returns = self._calculate_strategy_daily_returns()
            
            if dates is None or cumulative_returns is None or len(dates) == 0:
                QMessageBox.information(self, "提示", "暂无策略收益数据")
                return
            
            # 创建图表窗口
            window = StrategyChartWindow("策略累计收益率走势", dates, cumulative_returns, self)
            window.show()
            
        except Exception as e:
            logger.error(f"显示策略图表弹窗时出错: {str(e)}", exc_info=True)
            QMessageBox.warning(self, "错误", f"显示图表弹窗时出错: {str(e)}")
    
    
    def _draw_strategy_cumulative_return_chart(self):
        """绘制策略累计收益率图表"""
        try:
            # 清空策略图表
            self.strategy_fig.clear()
            
            # 计算策略累计收益率
            dates, cumulative_returns = self._calculate_strategy_daily_returns()
            
            if dates is None or cumulative_returns is None or len(dates) == 0:
                # 如果没有数据，显示提示信息
                ax = self.strategy_fig.add_subplot(111)
                ax.text(0.5, 0.5, '暂无策略收益数据', 
                       horizontalalignment='center', verticalalignment='center',
                       transform=ax.transAxes, fontsize=16, color='gray')
                ax.set_title('策略累计收益率')
                self.strategy_canvas.draw()
                return
            
            # 创建图表
            ax = self.strategy_fig.add_subplot(111)
            
            # 将累计收益率转换为百分比
            cumulative_returns_pct = [r * 100 for r in cumulative_returns]
            
            # 绘制累计收益率曲线
            ax.plot(dates, cumulative_returns_pct, linewidth=2, color='blue', label='策略累计收益率')
            
            # 添加零轴参考线
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.7, linewidth=0.8)
            
            # 设置图表标题和标签
            ax.set_title('策略累计收益率走势', fontsize=14, fontweight='bold')
            ax.set_xlabel('日期', fontsize=12)
            ax.set_ylabel('累计收益率 (%)', fontsize=12)
            
            # 设置网格
            ax.grid(True, alpha=0.3)
            
            # 格式化日期轴
            import matplotlib.dates as mdates
            from datetime import datetime
            
            # 转换日期为datetime对象以便matplotlib处理
            datetime_dates = [datetime.combine(d, datetime.min.time()) for d in dates]
            ax.clear()  # 清除之前的绘图
            ax.plot(datetime_dates, cumulative_returns_pct, linewidth=2, color='blue', label='策略累计收益率')
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.7, linewidth=0.8)
            
            # 设置日期格式
            if len(datetime_dates) > 0:
                date_range = (max(datetime_dates) - min(datetime_dates)).days
                if date_range > 365:
                    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
                    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
                elif date_range > 90:
                    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
                    ax.xaxis.set_major_locator(mdates.MonthLocator())
                else:
                    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
                    ax.xaxis.set_major_locator(mdates.WeekdayLocator())
            
            # 旋转日期标签以避免重叠
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            
            # 设置图表样式
            ax.set_title('策略累计收益率走势', fontsize=14, fontweight='bold')
            ax.set_xlabel('日期', fontsize=12)
            ax.set_ylabel('累计收益率 (%)', fontsize=12)
            ax.grid(True, alpha=0.3)
            
            # 添加统计信息
            if cumulative_returns_pct:
                final_return = cumulative_returns_pct[-1]
                max_return = max(cumulative_returns_pct)
                min_return = min(cumulative_returns_pct)
                
                # 在图表上添加统计信息
                info_text = f'期末收益率: {final_return:.2f}%\n最大收益率: {max_return:.2f}%\n最大回撤: {min_return:.2f}%'
                ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
                       verticalalignment='top', bbox=dict(boxstyle='round', 
                       facecolor='lightblue', alpha=0.8), fontsize=10)
            
            # 调整布局以避免标签被截断
            self.strategy_fig.tight_layout()
            
            # 刷新画布
            self.strategy_canvas.draw()
            
        except Exception as e:
            logger.error(f"绘制策略累计收益率图表时出错: {str(e)}", exc_info=True)
            # 显示错误信息
            try:
                self.strategy_fig.clear()
                ax = self.strategy_fig.add_subplot(111)
                ax.text(0.5, 0.5, f'绘制图表时出错:\n{str(e)}', 
                       horizontalalignment='center', verticalalignment='center',
                       transform=ax.transAxes, fontsize=12, color='red')
                ax.set_title('策略累计收益率')
                self.strategy_canvas.draw()
            except:
                pass
    
    def _draw_daily_returns_chart(self):
        """绘制策略每日收益率走势图表"""
        try:
            # 清空每日收益率图表
            self.daily_returns_fig.clear()
            
            # 计算策略每日收益率数据
            dates, daily_returns = self._calculate_strategy_daily_returns_only()
            
            if dates is None or daily_returns is None or len(dates) == 0:
                # 如果没有数据，显示提示信息
                ax = self.daily_returns_fig.add_subplot(111)
                ax.text(0.5, 0.5, '暂无每日收益数据', 
                       horizontalalignment='center', verticalalignment='center',
                       transform=ax.transAxes, fontsize=16, color='gray')
                ax.set_title('策略每日收益率走势')
                self.daily_returns_canvas.draw()
                return
            
            # 创建图表
            ax = self.daily_returns_fig.add_subplot(111)
            
            # 将每日收益率转换为百分比
            daily_returns_pct = [r * 100 for r in daily_returns]
            
            # 使用索引位置而不是真实日期来避免非交易日空隙
            x_positions = list(range(len(dates)))  # 使用连续的索引位置
            
            # 绘制每日收益率柱状图
            colors = ['green' if r >= 0 else 'red' for r in daily_returns_pct]
            bars = ax.bar(x_positions, daily_returns_pct, color=colors, alpha=0.7, width=0.8, label='每日收益率')
            
            # 设置X轴标签为日期，但位置是连续的索引
            if len(dates) > 0:
                # 根据数据点数量决定显示哪些日期标签
                if len(dates) <= 10:
                    # 少于10个点，显示所有日期
                    tick_positions = x_positions
                    tick_labels = [d.strftime('%m-%d') for d in dates]
                elif len(dates) <= 30:
                    # 30个点以内，每隔2-3个显示一个
                    step = max(1, len(dates) // 8)
                    tick_positions = x_positions[::step]
                    tick_labels = [dates[i].strftime('%m-%d') for i in range(0, len(dates), step)]
                else:
                    # 超过30个点，显示更少的标签
                    step = max(1, len(dates) // 10)
                    tick_positions = x_positions[::step]
                    tick_labels = [dates[i].strftime('%m-%d') for i in range(0, len(dates), step)]
                
                ax.set_xticks(tick_positions)
                ax.set_xticklabels(tick_labels, rotation=45)
            
            # 启用网格
            ax.grid(True, alpha=0.3)
            
            # 添加十字线交互功能（参考策略累计收益率放大图）
            try:
                # 初始化十字线相关属性
                if not hasattr(self, 'daily_crosshair_visible'):
                    self.daily_crosshair_visible = False
                    self.daily_horizontal_line = None
                    self.daily_vertical_line = None
                    self.daily_text_annotation = None
                
                def on_daily_axes_enter(event):
                    """鼠标进入坐标轴区域时显示十字线"""
                    if event.inaxes == ax:
                        self.daily_crosshair_visible = True
                
                def on_daily_axes_leave(event):
                    """鼠标离开坐标轴区域时隐藏十字线"""
                    if event.inaxes == ax:
                        self.daily_crosshair_visible = False
                        self.remove_daily_crosshair()
                        self.daily_returns_canvas.draw_idle()
                
                def on_daily_mouse_move(event):
                    """处理鼠标移动事件，更新十字线位置"""
                    if not event.inaxes == ax or not self.daily_crosshair_visible:
                        return
                        
                    x, y = event.xdata, event.ydata
                    if x is None or y is None:
                        return
                    
                    # 移除旧的十字线
                    self.remove_daily_crosshair()
                    
                    # 绘制新的十字线
                    self.daily_horizontal_line = ax.axhline(y=y, color='gray', linestyle='--', alpha=0.5, zorder=1)
                    self.daily_vertical_line = ax.axvline(x=x, color='gray', linestyle='--', alpha=0.5, zorder=1)
                    
                    # 获取最近的数据点（基于索引位置）
                    try:
                        # 现在x是索引位置，找到最接近的整数索引
                        closest_idx = round(x)
                        if 0 <= closest_idx < len(dates) and 0 <= closest_idx < len(daily_returns_pct):
                            closest_date = dates[closest_idx]
                            closest_value = daily_returns_pct[closest_idx]
                            
                            # 格式化显示文本
                            date_str = closest_date.strftime('%Y-%m-%d')
                            text = f"日期: {date_str}\\n收益率: {closest_value:.2f}%"
                        else:
                            # 如果索引超出范围，显示位置信息
                            text = f"位置: {x:.1f}\\n数值: {y:.2f}%"
                            
                    except Exception as e:
                        # 如果出错，显示基本坐标信息
                        text = f"位置: {x:.1f}\\n数值: {y:.2f}%"
                    
                    # 确定文本位置
                    xlim = ax.get_xlim()
                    ylim = ax.get_ylim()
                    
                    # 根据鼠标位置调整文本位置，避免超出边界
                    if x > (xlim[0] + xlim[1]) / 2:
                        # 鼠标在右侧，文本放左侧
                        text_x = x - (xlim[1] - xlim[0]) * 0.15
                        ha = 'right'
                    else:
                        # 鼠标在左侧，文本放右侧
                        text_x = x + (xlim[1] - xlim[0]) * 0.02
                        ha = 'left'
                        
                    if y > (ylim[0] + ylim[1]) / 2:
                        # 鼠标在上方，文本放下方
                        text_y = y - (ylim[1] - ylim[0]) * 0.1
                        va = 'top'
                    else:
                        # 鼠标在下方，文本放上方
                        text_y = y + (ylim[1] - ylim[0]) * 0.02
                        va = 'bottom'
                    
                    self.daily_text_annotation = ax.text(text_x, text_y, text,
                                                  bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
                                                  ha=ha, va=va, fontsize=9)
                                                  
                    self.daily_returns_canvas.draw_idle()
                
                def remove_daily_crosshair():
                    """移除十字线和注释"""
                    try:
                        if hasattr(self, 'daily_horizontal_line') and self.daily_horizontal_line:
                            try:
                                self.daily_horizontal_line.remove()
                            except:
                                # 如果remove()失败，尝试设置为不可见
                                self.daily_horizontal_line.set_visible(False)
                            self.daily_horizontal_line = None
                        if hasattr(self, 'daily_vertical_line') and self.daily_vertical_line:
                            try:
                                self.daily_vertical_line.remove()
                            except:
                                # 如果remove()失败，尝试设置为不可见
                                self.daily_vertical_line.set_visible(False)
                            self.daily_vertical_line = None
                        if hasattr(self, 'daily_text_annotation') and self.daily_text_annotation:
                            try:
                                self.daily_text_annotation.remove()
                            except:
                                # 如果remove()失败，尝试设置为不可见
                                self.daily_text_annotation.set_visible(False)
                            self.daily_text_annotation = None
                    except Exception as e:
                        # 忽略清理过程中的错误
                        pass
                
                # 将方法绑定到实例以便后续调用
                self.remove_daily_crosshair = remove_daily_crosshair
                
                # 绑定事件
                self.daily_returns_canvas.mpl_connect('motion_notify_event', on_daily_mouse_move)
                self.daily_returns_canvas.mpl_connect('axes_enter_event', on_daily_axes_enter)
                self.daily_returns_canvas.mpl_connect('axes_leave_event', on_daily_axes_leave)
                
            except Exception as e:
                # 如果交互功能失败，继续绘制基本图表
                logger.warning(f"添加每日收益率图表十字线功能失败: {e}")
                pass
            
            # 添加零轴参考线
            ax.axhline(y=0, color='gray', linestyle='-', alpha=0.8, linewidth=1)
            
            # 设置图表样式
            ax.set_title('策略每日收益率走势', fontsize=14, fontweight='bold')
            ax.set_xlabel('日期', fontsize=12)
            ax.set_ylabel('每日收益率 (%)', fontsize=12)
            ax.grid(True, alpha=0.3)
            
            # 添加统计信息
            if daily_returns_pct:
                avg_return = sum(daily_returns_pct) / len(daily_returns_pct)
                max_return = max(daily_returns_pct)
                min_return = min(daily_returns_pct)
                positive_days = sum(1 for r in daily_returns_pct if r > 0)
                total_days = len(daily_returns_pct)
                win_rate = (positive_days / total_days) * 100 if total_days > 0 else 0
                
                stats_text = f'平均日收益: {avg_return:.2f}%\n最大日收益: {max_return:.2f}%\n最小日收益: {min_return:.2f}%\n胜率: {win_rate:.1f}%'
                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            # 调整布局避免标签重叠
            self.daily_returns_fig.tight_layout()
            
            # 刷新画布
            self.daily_returns_canvas.draw()
            
        except Exception as e:
            logger.error(f"绘制每日收益率图表时出错: {str(e)}", exc_info=True)
            # 显示错误信息
            try:
                self.daily_returns_fig.clear()
                ax = self.daily_returns_fig.add_subplot(111)
                ax.text(0.5, 0.5, f'绘制图表时出错:\n{str(e)}', 
                       horizontalalignment='center', verticalalignment='center',
                       transform=ax.transAxes, fontsize=12, color='red')
                ax.set_title('策略每日收益率走势')
                self.daily_returns_canvas.draw()
            except:
                pass
    
    def _calculate_strategy_daily_returns_only(self):
        """计算策略的每日收益率（非累计）"""
        try:
            if not self.multi_results:
                return None, None
            
            logger.info("开始计算策略每日收益率")
            
            # 收集所有交易的日度收益
            daily_returns = {}  # {date: [return1, return2, ...]}
            
            for result in self.multi_results.values():
                try:
                    stock_code = result.get('stock_code', '')
                    # 从trade_log DataFrame获取交易数据
                    trade_log_df = result.get('trade_log')
                    
                    if trade_log_df is not None and not trade_log_df.empty:
                        for _, trade_row in trade_log_df.iterrows():
                            # 查找卖出日期（可能的列名）
                            sell_date = None
                            for col in ['卖出日期', 'sell_date', '清仓日期']:
                                if col in trade_row.index and pd.notna(trade_row[col]):
                                    sell_date = trade_row[col]
                                    break
                            
                            if sell_date:
                                if isinstance(sell_date, str):
                                    sell_date = pd.to_datetime(sell_date).date()
                                elif hasattr(sell_date, 'date'):
                                    sell_date = sell_date.date()
                                
                                # 获取交易收益率（可能的列名）
                                return_rate = None
                                for col in ['交易收益率(%)', 'return_rate', '收益率']:
                                    if col in trade_row.index and pd.notna(trade_row[col]):
                                        return_rate = trade_row[col]
                                        break
                                
                                if return_rate is not None:
                                    # 如果是百分比形式，转换为小数
                                    if isinstance(return_rate, str) and '%' in return_rate:
                                        return_rate = float(return_rate.replace('%', '')) / 100
                                    elif return_rate > 1:  # 假设大于1的是百分比形式（如5表示5%）
                                        return_rate = return_rate / 100
                                    
                                    if sell_date not in daily_returns:
                                        daily_returns[sell_date] = []
                                    daily_returns[sell_date].append(return_rate)
                        
                except Exception as e:
                    logger.warning(f"处理股票 {result.get('stock_code', '')} 的交易数据时出错: {str(e)}")
                    continue
            
            if not daily_returns:
                logger.warning("没有找到有效的交易数据")
                return None, None
            
            logger.info(f"收集到 {len(daily_returns)} 个交易日的收益数据")
            
            # 按日期排序
            sorted_dates = sorted(daily_returns.keys())
            
            # 计算每日收益率（当日所有交易收益率之和，不累计）
            dates = []
            daily_return_values = []
            
            for date in sorted_dates:
                # 当日收益率 = 当日所有交易收益率之和
                day_return = sum(daily_returns[date])
                
                dates.append(date)
                daily_return_values.append(day_return)
            
            logger.info(f"计算完成，共 {len(dates)} 个交易日的每日收益率数据")
            return dates, daily_return_values
            
        except Exception as e:
            logger.error(f"计算策略每日收益率时出错: {str(e)}", exc_info=True)
            return None, None
    
    def _show_daily_returns_chart_popup(self):
        """显示每日收益率图表弹窗"""
        try:
            # 获取数据
            dates, daily_returns = self._calculate_strategy_daily_returns_only()
            
            if dates is None or daily_returns is None or len(dates) == 0:
                QMessageBox.information(self, "提示", "暂无每日收益数据")
                return
            
            # 创建图表窗口
            window = DailyReturnsChartWindow("策略每日收益率走势", dates, daily_returns, self)
            window.show()
            
        except Exception as e:
            logger.error(f"显示每日收益率图表弹窗时出错: {str(e)}", exc_info=True)
            QMessageBox.warning(self, "错误", f"显示图表弹窗时出错: {str(e)}")
    
    def _parse_single_condition(self, condition_text):
        """解析单一条件文本，返回回测函数所需的参数，包括卖出比例"""
        condition_text = condition_text.strip()
        
        # 初始化卖出比例
        sell_ratio = 100.0  # 默认100%卖出
        
        # 检查是否包含卖出比例信息
        if "(卖出" in condition_text and "%)" in condition_text:
            # 提取卖出比例
            import re
            ratio_match = re.search(r'\(卖出(\d+(?:\.\d+)?)%\)', condition_text)
            if ratio_match:
                sell_ratio = float(ratio_match.group(1))
                # 移除卖出比例部分，保留主要条件
                condition_text = re.sub(r'\s*\(卖出\d+(?:\.\d+)?%\)', '', condition_text).strip()
        
        # 解析浮盈浮亏百分比条件 - 增加最大浮亏超过
        if any(condition in condition_text for condition in ["浮盈超过", "浮亏超过", "最大浮盈超过", "最大浮亏超过"]):
            parts = condition_text.split()
            if len(parts) == 2:
                condition_type = parts[0]
                percentage_str = parts[1].replace('%', '')
                try:
                    percentage_value = float(percentage_str)
                    # 对于浮盈浮亏条件，返回特殊标识，包含卖出比例
                    return condition_type, "百分比条件", "", True, percentage_value, sell_ratio
                except ValueError:
                    logger.warning(f"无法解析百分比条件: {condition_text}")
                    return "", "", "", False, 0, 100.0
        
        # 解析增加和减少条件
        if "增加" in condition_text or "减少" in condition_text:
            parts = condition_text.split()
            if len(parts) == 2:
                indicator = parts[0]
                condition = parts[1]
                # 对于增加/减少条件，返回参数：indicator1, condition, indicator2, use_value, value, sell_ratio
                return indicator, condition, "", False, 0, sell_ratio
        
        # 解析常规比较条件
        parts = condition_text.split()
        if len(parts) >= 3:
            indicator1 = parts[0]
            condition = parts[1]
            
            # 检查第三部分是否为指标名称或数值
            indicator2_or_value = ' '.join(parts[2:])
            
            try:
                value = float(indicator2_or_value)
                # 如果能转换为数值，则是自定义值
                return indicator1, condition, "", True, value, sell_ratio
            except ValueError:
                # 如果不能转换为数值，则是指标2
                return indicator1, condition, indicator2_or_value, False, 0, sell_ratio
        
        # 默认返回空条件
        return "", "", "", False, 0, 100.0
    
    def _update_results_table(self):
        """更新结果表格"""
        try:
            if not self.multi_results:
                logger.warning("更新结果表：没有有效的回测结果") # 使用 logger
                # QMessageBox.warning(self, "结果更新", "没有有效的回测结果") # 可以考虑移除重复的UI提示
                return

            self.table_stock_map = {}

            # !!! 重要: 禁用默认排序，因为我们通过 sectionClicked 手动处理
            self.results_table.setSortingEnabled(False)

            all_results = []
            for stock_code, result in self.multi_results.items():
                total_return = result.get('total_return', 0)
                all_results.append((stock_code, result, total_return))

            # 不再进行初始排序，让用户点击表头决定
            # all_results.sort(key=lambda x: x[2], reverse=True) # 移除初始排序

            self.results_table.setRowCount(len(all_results))

            # 填充表格 (省略填充细节, 保持不变)
            for row, (stock_code, result, _) in enumerate(all_results):
                final_portfolio = result.get('final_portfolio', 0)
                total_return = result.get('total_return', 0)
                annual_return = result.get('annual_return', 0)
                max_drawdown = result.get('max_drawdown', 0)
                win_rate = result.get('win_rate', 0)
                total_trades = result.get('total_trades', 0)
                winning_trades = result.get('winning_trades', 0)
                sharpe_ratio = result.get('sharpe_ratio', 0)

                trade_stats = result.get('trade_stats', {})
                avg_profit = trade_stats.get('avg_profit', 0)
                avg_loss = trade_stats.get('avg_loss', 0)
                profit_loss_ratio = trade_stats.get('profit_loss_ratio', 0)
                max_profit = trade_stats.get('max_profit', 0)

                stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
                stock_display = f"{stock_code} - {stock_name}" if stock_name else stock_code

                code_item = QTableWidgetItem()
                code_item.setText(stock_display)
                code_item.setData(Qt.ItemDataRole.UserRole, stock_code)
                self.results_table.setItem(row, 0, code_item)

                final_portfolio_wan = final_portfolio / 10000.0
                final_item = NumericTableItem(final_portfolio_wan, f"{final_portfolio_wan:.2f}")
                self.results_table.setItem(row, 1, final_item)

                return_percent = round(total_return * 100, 2)
                return_item = NumericTableItem(return_percent, f"{return_percent:.2f}")
                self.results_table.setItem(row, 2, return_item)

                annual_percent = round(annual_return * 100, 2)
                annual_item = NumericTableItem(annual_percent, f"{annual_percent:.2f}")
                self.results_table.setItem(row, 3, annual_item)

                drawdown_percent = round(max_drawdown * 100, 2)
                drawdown_item = NumericTableItem(drawdown_percent, f"{drawdown_percent:.2f}")
                self.results_table.setItem(row, 4, drawdown_item)

                winrate_percent = round(win_rate * 100, 2)
                winrate_item = NumericTableItem(winrate_percent, f"{winrate_percent:.2f}")
                self.results_table.setItem(row, 5, winrate_item)

                trades_item = NumericTableItem(total_trades, f"{int(total_trades)}")
                self.results_table.setItem(row, 6, trades_item)

                wins_item = NumericTableItem(winning_trades, f"{int(winning_trades)}")
                self.results_table.setItem(row, 7, wins_item)

                avg_profit_percent = round(avg_profit * 100, 2)
                avg_profit_item = NumericTableItem(avg_profit_percent, f"{avg_profit_percent:.2f}")
                self.results_table.setItem(row, 8, avg_profit_item)

                avg_loss_percent = round(avg_loss * 100, 2)
                avg_loss_item = NumericTableItem(avg_loss_percent, f"{avg_loss_percent:.2f}")
                self.results_table.setItem(row, 9, avg_loss_item)

                pl_ratio = round(profit_loss_ratio, 2)
                pl_ratio_item = NumericTableItem(pl_ratio, f"{pl_ratio:.2f}")
                self.results_table.setItem(row, 10, pl_ratio_item)

                # 期望收益(%) = 胜率 × 平均盈利 - 败率 × 平均亏损
                expected_return = win_rate * avg_profit * 100 - (1 - win_rate) * avg_loss * 100
                expected_return_percent = round(expected_return, 2)
                expected_return_item = NumericTableItem(expected_return_percent, f"{expected_return_percent:.2f}")
                self.results_table.setItem(row, 11, expected_return_item)

                sharpe = round(sharpe_ratio, 2)
                sharpe_item = NumericTableItem(sharpe, f"{sharpe:.2f}")
                self.results_table.setItem(row, 12, sharpe_item)

                # 最大单笔收益(%) - 先确保是有效浮点数
                max_profit_raw = trade_stats.get('max_profit', 0)
                try:
                    # 确保用于排序的值是float类型
                    max_profit = float(max_profit_raw)
                except (ValueError, TypeError):
                    max_profit = 0.0  # 转换失败使用默认值

                # 然后继续处理
                max_profit_percent = round(max_profit * 100, 2)
                max_profit_item = NumericTableItem(max_profit_percent, f"{max_profit_percent:.2f}")
                self.results_table.setItem(row, 13, max_profit_item)

                # ... (颜色设置代码) ...
                if total_return > 0: return_item.setForeground(QColor('red')); code_item.setForeground(QColor('red'))
                elif total_return < 0: return_item.setForeground(QColor('green')); code_item.setForeground(QColor('green'))
                if annual_return > 0: annual_item.setForeground(QColor('red'))
                elif annual_return < 0: annual_item.setForeground(QColor('green'))
                drawdown_item.setForeground(QColor('green'))
                if win_rate > 0.45: winrate_item.setForeground(QColor('red'))
                else: winrate_item.setForeground(QColor('green'))
                avg_profit_item.setForeground(QColor('red'))
                avg_loss_item.setForeground(QColor('green'))
                if profit_loss_ratio > 1: pl_ratio_item.setForeground(QColor('red'))
                else: pl_ratio_item.setForeground(QColor('green'))
                if sharpe_ratio > 1: sharpe_item.setForeground(QColor('red'))
                else: sharpe_item.setForeground(QColor('green'))

                self.table_stock_map[row] = stock_code

            self.results_table.resizeColumnsToContents()

            # 恢复排序功能，以便显示排序箭头，但实际排序由 sectionClicked 控制
            self.results_table.setSortingEnabled(True)

            # 断开/重连 itemSelectionChanged 信号
            try:
                self.results_table.itemSelectionChanged.disconnect(self._on_table_selection_changed)
            except TypeError: # Catch the error if it was never connected
                 pass
            self.results_table.itemSelectionChanged.connect(self._on_table_selection_changed)

        except Exception as e:
            logger.error(f"更新结果表格时出错: {str(e)}", exc_info=True)
    
    def _on_table_selection_changed(self):
        """处理表格选择变更事件，联动图表高亮显示对应曲线"""
        # >> 添加：先清除交易明细可能产生的高亮
        self._clear_previous_highlight()
        # << 添加结束
        try:
            # 获取当前选中的行
            selected_items = self.results_table.selectedItems()
            if not selected_items:
                return
                
            # 获取选中行的行号和股票代码
            row = selected_items[0].row()
            
            # 从表格中获取股票代码（第一列）
            stock_code_item = self.results_table.item(row, 0)
            if not stock_code_item:
                logger.warning(f"行 {row} 的股票代码项为空")
                return
                
            stock_code = stock_code_item.data(Qt.ItemDataRole.UserRole)
            
            # 备用方法：从映射中获取股票代码
            if not stock_code and row in self.table_stock_map:
                stock_code = self.table_stock_map[row]
                
            if not stock_code:
                logger.warning(f"无法获取行 {row} 的股票代码")
                return
                
            logger.info(f"表格选择变更: 行={row}, 股票代码={stock_code}")
                
            # 找到对应的曲线并高亮显示
            self._highlight_curve_by_stock_code(stock_code)
            
        except Exception as e:
            logger.error(f"处理表格选择变更时出错: {str(e)}", exc_info=True)
    
    def _highlight_curve_by_stock_code(self, stock_code):
        """根据股票代码高亮显示对应的曲线"""
        try:
            # 确保有效的股票代码
            if not stock_code:
                logger.warning("高亮曲线时收到空的股票代码")
                return
                
            logger.info(f"尝试高亮股票代码: {stock_code}")
                
            # 查找对应的曲线
            target_line = None
            for line, info in self.line_stock_map.items():
                if info['code'] == stock_code:
                    target_line = line
                    logger.info(f"找到对应曲线，股票代码: {info['code']}")
                    break
            
            if not target_line:
                logger.warning(f"未找到股票代码 {stock_code} 对应的曲线")
                return
                
            # 更新信息文本
            info = self.line_stock_map[target_line]
            stock_display = f"{info['code']} - {info['name']}" if info['name'] else info['code']
            self.info_text.set_text(f"股票: {stock_display}\n收益率: {info['return']:.2f}%")
            self.info_text.set_visible(True)
            
            # 高亮显示选中的曲线
            for line in self.line_stock_map:
                if line == target_line:
                    line.set_linewidth(3.0)  # 加粗选中的曲线
                    line.set_alpha(1.0)      # 选中的曲线完全不透明
                else:
                    line.set_linewidth(1.0)  # 其他曲线正常宽度
                    line.set_alpha(0.5)      # 其他曲线半透明
            
            # 更新表格选择
            found_row = -1
            
            # 首先尝试通过表格中第一列的股票代码查找
            for row in range(self.results_table.rowCount()):
                code_item = self.results_table.item(row, 0)
                if code_item and stock_code in code_item.data(Qt.ItemDataRole.UserRole):  # 修改为包含检查，因为现在是"代码-名称"格式
                    found_row = row
                    logger.debug(f"通过股票代码 {stock_code} 找到行 {row}")
                    break
            
            # 如果没找到，尝试使用映射关系
            if found_row < 0:
                for row, code in self.table_stock_map.items():
                    if code == stock_code:
                        found_row = row
                        logger.debug(f"通过映射关系找到股票 {stock_code} 在行 {row}")
                        break
            
            if found_row >= 0:
                # 获取当前选中行
                current_row = -1
                if self.results_table.selectedItems():
                    current_row = self.results_table.selectedItems()[0].row()
                    
                # 如果找到了对应行并且与当前选中行不同
                if found_row != current_row:
                    # 取消现有选择
                    self.results_table.clearSelection()
                    # 确保行可见
                    self.results_table.scrollToItem(self.results_table.item(found_row, 0))
                    # 选择新行 - 不触发信号以避免循环
                    self.results_table.itemSelectionChanged.disconnect(self._on_table_selection_changed)
                    self.results_table.selectRow(found_row)
                    self.results_table.itemSelectionChanged.connect(self._on_table_selection_changed)
            else:
                logger.warning(f"无法在表格中找到股票代码 {stock_code} 对应的行")
            
            # 更新图表
            self.canvas.draw()
        except Exception as e:
            logger.error(f"高亮显示曲线时出错: {str(e)}", exc_info=True)
    
    def _draw_comparison_chart(self):
        """绘制多股票收益曲线对比图"""
        try:
            if not self.multi_results:
                return
            
            # 清空图表
            self.fig.clear()
            
            # 创建图表
            chart_ax = self.fig.add_subplot(111)
            
            # 存储曲线与股票代码的映射关系
            self.line_stock_map = {}
            
            # 保存原始数据，用于reset时恢复
            self.original_chart_data = {}
            
            # 记录当前选中的股票代码
            self.selected_stock_code = None
            
            # 初始化annotation为None
            self.annotation = None
            
            # 首先收集所有股票的所有交易日
            all_trading_dates_set = set()
            stock_dates_map = {}
            
            # 第一次循环：收集所有股票的所有交易日
            for stock_code, result in self.multi_results.items():
                if 'equity_curve' not in result:
                    logger.warning(f"股票 {stock_code} 的回测结果中没有equity_curve数据")
                    continue
                    
                equity_curve = result['equity_curve']
                logger.info(f"处理股票 {stock_code} 的equity_curve，类型: {type(equity_curve)}")
                
                try:
                    # 获取日期 - 处理不同类型的equity_curve结构
                    dates_raw = None
                    
                    # 情况1: equity_curve是字典列表
                    if isinstance(equity_curve, list) and len(equity_curve) > 0 and isinstance(equity_curve[0], dict):
                        if 'date' in equity_curve[0]:
                            dates_raw = [entry['date'] for entry in equity_curve]
                            logger.info(f"从字典列表中提取到日期，样本: {dates_raw[0]}")
                    
                    # 情况2: equity_curve是DataFrame
                    elif isinstance(equity_curve, pd.DataFrame):
                        # 如果日期是索引
                        if isinstance(equity_curve.index, pd.DatetimeIndex):
                            dates_raw = equity_curve.index
                            logger.info(f"从DataFrame索引中提取到日期，样本: {dates_raw[0]}")
                        # 如果有date列
                        elif 'date' in equity_curve.columns:
                            dates_raw = equity_curve['date'].values
                            logger.info(f"从DataFrame的date列中提取到日期，样本: {dates_raw[0]}")
                    
                    # 情况3: equity_curve可能是Series
                    elif isinstance(equity_curve, pd.Series) and hasattr(equity_curve, 'index'):
                        dates_raw = equity_curve.index
                        logger.info(f"从Series索引中提取到日期，样本: {dates_raw[0] if len(dates_raw) > 0 else None}")
                    
                    # 无法识别的结构
                    if dates_raw is None or len(dates_raw) == 0:
                        logger.warning(f"股票 {stock_code} 无法获取日期信息，equity_curve结构: {type(equity_curve)}")
                        continue
                        
                    # 转换日期格式
                    dates = None
                    if isinstance(dates_raw[0], str):
                        dates = pd.to_datetime(dates_raw)
                    else:
                        dates = dates_raw  # 已经是datetime对象
                        
                    # 保存每个股票的日期列表
                    stock_dates_map[stock_code] = dates
                    # 收集所有不同的交易日期
                    all_trading_dates_set.update(dates)
                    logger.info(f"股票 {stock_code} 添加了 {len(dates)} 个交易日")
                except Exception as e:
                    logger.warning(f"股票 {stock_code} 的日期处理失败: {e}", exc_info=True)
                    continue
                    
            # 将所有交易日期排序
            all_trading_dates = sorted(list(all_trading_dates_set))
            logger.info(f"共收集到 {len(all_trading_dates)} 个唯一交易日")
            
            if not all_trading_dates:
                logger.warning("没有有效的交易日期数据，无法绘制图表")
                return
            
            # 创建统一的日期索引映射
            date_to_index_map = {date: i for i, date in enumerate(all_trading_dates)}
            
            # 第二次循环：绘制曲线，使用统一的日期索引
            def get_scalar(v):
                # 递归取出标量
                while isinstance(v, (pd.Series, pd.DataFrame, np.ndarray, list)):
                    if hasattr(v, 'iloc'):
                        v = v.iloc[0]
                    elif hasattr(v, '__getitem__'):
                        v = v[0]
                    else:
                        break
                return v
            for stock_code, result in self.multi_results.items():
                if 'equity_curve' not in result or stock_code not in stock_dates_map:
                    continue

                equity_curve = result['equity_curve']
                dates = stock_dates_map[stock_code]
                
                # 获取投资组合价值 - 处理不同结构
                portfolio_values = None
                
                # 情况1: 字典列表
                if isinstance(equity_curve, list) and len(equity_curve) > 0 and isinstance(equity_curve[0], dict):
                    if 'portfolio_value' in equity_curve[0]:
                        portfolio_values = [entry['portfolio_value'] for entry in equity_curve]
                
                # 情况2: DataFrame
                elif isinstance(equity_curve, pd.DataFrame):
                    if 'portfolio_value' in equity_curve.columns:
                        portfolio_values = equity_curve['portfolio_value'].values
                    # 有些系统可能用不同的列名
                    elif '组合价值' in equity_curve.columns:
                        portfolio_values = equity_curve['组合价值'].values
                    elif '总资产' in equity_curve.columns:
                        portfolio_values = equity_curve['总资产'].values
                
                # 情况3: Series
                elif isinstance(equity_curve, pd.Series):
                    portfolio_values = equity_curve.values
                
                # 备用方法：从回测结果中提取其他信息
                if portfolio_values is None and 'portfolio_values' in result:
                    portfolio_values = result['portfolio_values']
                
                if portfolio_values is None:
                    logger.warning(f"股票 {stock_code} 无法获取投资组合价值")
                    continue
                
                logger.info(f"股票 {stock_code} 提取到 {len(portfolio_values)} 个投资组合价值点")

                # 检查数据是否为空或长度不匹配
                if len(dates) == 0 or len(portfolio_values) == 0:
                    logger.warning(f"股票 {stock_code} 数据为空")
                    continue
                    
                if len(dates) != len(portfolio_values):
                    logger.warning(f"股票 {stock_code} 日期和价值长度不匹配: {len(dates)} vs {len(portfolio_values)}")
                    # 取较短的长度
                    min_len = min(len(dates), len(portfolio_values))
                    dates = dates[:min_len]
                    portfolio_values = portfolio_values[:min_len]

                # 计算归一化的收益率曲线（从1开始）
                initial_value = get_scalar(portfolio_values[0])
                if initial_value == 0:
                    logger.warning(f"股票 {stock_code} 的初始值为零，无法归一化")
                    normalized_values = [1.0] * len(portfolio_values)
                else:
                    normalized_values = [float(get_scalar(value)) / float(initial_value) for value in portfolio_values]
    
                # 创建DataFrame以处理数据
                df = pd.DataFrame({
                    'date': dates,
                    'value': normalized_values
                })
                
                # 确保日期索引已排序
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.set_index('date', inplace=True)
                df.sort_index(inplace=True)
                
                # 将日期映射到统一的索引值
                x_values = [date_to_index_map[date] for date in df.index]
                
                # 获取股票名称
                stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
                stock_display = f"{stock_code} - {stock_name}" if stock_name else stock_code
                
                # 绘制曲线，使用简化标签 - 只显示股票代码和收益率
                line, = chart_ax.plot(
                    x_values, 
                    df['value'].values, 
                    picker=5, 
                    label=f"{stock_code} ({result.get('total_return', 0)*100:.1f}%)"
                )
    
                # 保存曲线和股票的对应关系
                self.line_stock_map[line] = {
                    'code': stock_code,
                    'name': stock_name,
                    'return': result.get('total_return', 0) * 100,
                    'dates': df.index.tolist(),
                    'values': df['value'].tolist(),
                    'x_values': x_values
                }
                
                # 保存原始数据，用于reset时恢复
                self.original_chart_data[stock_code] = {
                    'code': stock_code,
                    'name': stock_name,
                    'return': result.get('total_return', 0) * 100,
                    'dates': df.index.tolist(),
                    'values': df['value'].tolist(),
                    'x_values': x_values,
                    'color': line.get_color()
                }
            
            # 添加基准线（1.0）
            chart_ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
            
            # 添加图表标签
            chart_ax.set_title('多股票回测收益对比 (点击曲线查看详情，使用工具栏交互)')
            chart_ax.set_xlabel('日期')
            chart_ax.set_ylabel('归一化收益（初始值=1）')
            chart_ax.grid(True, alpha=0.3)
            # 删除图例显示，避免占用图表空间
            # chart_ax.legend(loc='upper left')

            # 格式化x轴日期标签
            import matplotlib.dates as mdates
            from matplotlib.ticker import FuncFormatter, MultipleLocator
            
            # 收集所有交易日并创建映射
            all_trading_dates = []
            for stock_code, data in self.original_chart_data.items():
                all_trading_dates.extend(data['dates'])
            all_trading_dates = sorted(list(set(all_trading_dates)))  # 去重并排序
            
            # 定义格式化函数，将索引转换为对应的日期字符串
            def date_formatter(x, pos):
                idx = int(round(x))
                if idx >= 0 and idx < len(all_trading_dates):
                    return all_trading_dates[idx].strftime('%Y-%m-%d')
                return ''
            
            # 设置自定义刻度定位器和格式化器
            chart_ax.xaxis.set_major_formatter(FuncFormatter(date_formatter))
            
            # 根据总交易日数量设置适当的刻度间隔
            total_days = len(all_trading_dates)
            
            # 根据交易日数量确定合适的刻度间隔
            if total_days <= 20:
                tick_interval = 1  # 少于20天，每天显示
            elif total_days <= 60:
                tick_interval = 5  # 1-2个月，每5天左右
            elif total_days <= 120:
                tick_interval = 10  # 约4个月，每10天
            elif total_days <= 250:
                tick_interval = 20  # 约1年，每20个交易日(约1个月)
            elif total_days <= 500:
                tick_interval = 40  # 约2年，每40个交易日(约2个月)
            else:
                tick_interval = 60  # 更长期，每60个交易日(约3个月)
            
            # 使用MultipleLocator设置刻度位置
            chart_ax.xaxis.set_major_locator(MultipleLocator(tick_interval))

            # 自动格式化日期标签
            self.fig.autofmt_xdate(rotation=45, ha='right')

            # 增加底部边距，确保日期标签完全可见
            self.fig.tight_layout(rect=[0, 0.1, 1, 1])

            # 添加点击事件处理
            self.fig.canvas.mpl_connect('pick_event', self._on_pick)
            
            # 保存ax引用，以便后续调用
            self.chart_ax = chart_ax
            
            # 添加信息显示的文本标签
            self.info_text = chart_ax.text(0.02, 0.98, '', transform=chart_ax.transAxes,
                                    verticalalignment='top', bbox=dict(boxstyle='round', 
                                    facecolor='wheat', alpha=0.5))
            self.info_text.set_visible(False)
            
            # 连接缩放事件
            self.zoom_id = self.fig.canvas.mpl_connect('draw_event', self._on_draw_event)
            
            # 确保工具栏更新为当前图形
            self.toolbar.update()
            
            # 更新画布
            self.canvas.draw()
            
        except Exception as e:
            logger.error(f"绘制对比图表时出错: {str(e)}", exc_info=True)
            import traceback
            traceback.print_exc()
    
    def _on_draw_event(self, event):
        """处理图表重绘事件，可用于检测放大/缩小操作后进行处理"""
        # 当图表重绘时，恢复选中的曲线信息显示
        try:
            if hasattr(self, 'selected_stock_code') and self.selected_stock_code:
                # 找到选中的股票
                selected_found = False
                for line, info in self.line_stock_map.items():
                    if info['code'] == self.selected_stock_code:
                        # 更新信息文本
                        stock_display = f"{info['code']} - {info['name']}" if info['name'] else info['code']
                        self.info_text.set_text(f"股票: {stock_display}\n收益率: {info['return']:.2f}%")
                        self.info_text.set_visible(True)
                        
                        # 确保文本框样式
                        self.info_text.set_bbox(dict(
                            boxstyle='round',
                            facecolor='lightyellow',
                            alpha=0.8,
                            edgecolor='orange',
                            pad=0.5
                        ))
                        
                        # 保持高亮显示
                        line.set_linewidth(3.0)
                        line.set_alpha(1.0)
                        selected_found = True
                    else:
                        # 其他线条保持正常宽度和透明度
                        line.set_linewidth(1.0)
                        line.set_alpha(0.5)
                
                # 如果找到了选中的股票，更新状态栏
                if selected_found:
                    for line, info in self.line_stock_map.items():
                        if info['code'] == self.selected_stock_code:
                            stock_display = f"{info['code']} - {info['name']}" if info['name'] else info['code']
                            self.statusBar().showMessage(f"当前选中股票: {stock_display} (收益率: {info['return']:.2f}%)", 3000)
                            break
        except Exception as e:
            logger.error(f"处理绘图事件时出错: {str(e)}", exc_info=True)
    
    def _on_pick(self, event):
        """处理曲线点击事件"""
        try:
            if not hasattr(self, 'chart_ax'):
                return
                
            # 获取被点击的曲线
            artist = event.artist
            if artist not in self.line_stock_map:
                logger.warning("找不到对应的股票数据")
                return
                
            # 获取曲线对应的股票信息
            stock_info = self.line_stock_map[artist]
            stock_code = stock_info['code']
            stock_name = stock_info['name']
            return_value = stock_info['return']
            
            # 创建显示字符串
            stock_display = f"{stock_code} - {stock_name}" if stock_name else stock_code
            
            # 设置选中状态
            self.selected_stock_code = stock_code
            
            # 遍历所有曲线，调整其样式
            for line, info in self.line_stock_map.items():
                if info['code'] == stock_code:
                    # 加粗选中的曲线
                    line.set_linewidth(3.0)
                    line.set_alpha(1.0)
                    # 更新信息文本
                    self.info_text.set_text(f"股票: {stock_display}\n收益率: {info['return']:.2f}%")
                    self.info_text.set_visible(True)
                    # 高亮表格中的对应行
                    self._highlight_curve_by_stock_code(stock_code)
                else:
                    # 降低其他曲线的显示度
                    line.set_linewidth(1.0)
                    line.set_alpha(0.5)
            
            # 获取点击位置的数据点索引
            x_data = artist.get_xdata()
            y_data = artist.get_ydata()
            
            ind = event.ind
            
            # 确保索引有效
            if len(ind) == 0:
                return
                
            # 获取最接近点击位置的数据点索引
            data_idx = ind[0]
            
            # 防止索引越界
            if data_idx >= len(x_data) or data_idx >= len(y_data):
                logger.warning(f"索引越界: {data_idx} >= {len(x_data)} 或 {len(y_data)}")
                return
                
            # 获取实际的x坐标（日期索引号）和y值
            x_value = x_data[data_idx]
            y_value = y_data[data_idx]
            
            # 获取对应的日期
            dates = stock_info['dates']
            if data_idx < len(dates):
                date_str = dates[data_idx].strftime('%Y-%m-%d')
                
                # 在状态栏显示详细信息
                self.statusBar().showMessage(
                    f"股票: {stock_display}, 日期: {date_str}, 价值: {y_value:.4f}, 收益率: {return_value:.2f}%", 
                    5000
                )
                
                # 清理所有图表上的旧标注
                self.clear_all_annotations()
                
                # 创建新注释
                self.annotation = self.chart_ax.annotate(
                    f"{date_str}\n{stock_code}\n{y_value:.4f}",
                    xy=(x_value, y_value),
                    xytext=(10, 10),
                    textcoords='offset points',
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=.2'),
                    bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7)
                )
            
            # 刷新画布
            self.canvas.draw()
        except Exception as e:
            logger.error(f"处理曲线点击事件时出错: {str(e)}", exc_info=True)
            
    def clear_all_annotations(self):
        """清除图表中所有标注"""
        try:
            # 移除当前保存的注释对象
            if hasattr(self, 'annotation') and self.annotation is not None:
                try:
                    self.annotation.remove()
                except:
                    pass
                self.annotation = None
            
            # 额外扫描所有文本对象，确保清理彻底
            if hasattr(self, 'chart_ax'):
                # 创建texts列表的副本以避免在迭代过程中修改集合
                texts_to_remove = list(self.chart_ax.texts)
                for text in texts_to_remove:
                    # 跳过不应该移除的文本（如坐标轴标签等）
                    if hasattr(text, 'get_position'):
                        if not isinstance(text, type(self.info_text)):
                            try:
                                text.remove()
                            except:
                                pass
        except Exception as e:
            logger.error(f"清除注释时出错: {str(e)}")
            # 即使出错也不会中断程序流程
    
    def _export_results(self):
        """导出回测结果为CSV文件"""
        try:
            if not self.multi_results:
                QMessageBox.warning(self, "导出结果", "没有回测结果可导出")
                return
            
            # 创建文件选择对话框
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出回测结果", "", "CSV文件 (*.csv);;所有文件 (*)"
            )
            
            if not file_path:
                return  # 用户取消了导出
            
            # 准备导出数据
            export_data = []
            
            for stock_code, result in self.multi_results.items():
                # 获取股票名称
                stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
                
                # 创建要导出的行数据
                row_data = {
                    "股票代码": stock_code,
                    "股票名称": stock_name,
                    "最终资产": result.get("final_portfolio", 0),
                    "收益率(%)": result.get("total_return", 0) * 100,
                    "年化收益(%)": result.get("annual_return", 0) * 100,
                    "最大回撤(%)": result.get("max_drawdown", 0) * 100,
                    "胜率(%)": result.get("win_rate", 0) * 100,
                    "交易次数": result.get("total_trades", 0),
                    "盈利次数": result.get("winning_trades", 0),
                    "夏普比率": result.get("sharpe_ratio", 0),
                    "手续费率(%)": result.get("commission_rate", 0) * 100,
                    "印花税率(%)": result.get("stamp_duty_rate", 0) * 100
                }
                
                # 添加交易统计信息
                trade_stats = result.get("trade_stats", {})
                row_data.update({
                    "平均盈利(%)": trade_stats.get("avg_profit", 0) * 100,
                    "平均亏损(%)": trade_stats.get("avg_loss", 0) * 100,
                    "盈亏比": trade_stats.get("profit_loss_ratio", 0),
                    "最大单笔收益(%)": trade_stats.get("max_profit", 0) * 100
                })
                
                export_data.append(row_data)
            
            # 创建DataFrame并导出为CSV
            df = pd.DataFrame(export_data)
            df.to_csv(file_path, index=False, encoding="utf-8-sig")  # 添加BOM头以支持中文
            
            # 显示成功消息
            self.statusBar().showMessage(f"成功导出结果到: {file_path}", 5000)
            
        except Exception as e:
            error_msg = f"导出结果时发生错误: {str(e)}"
            logger.error(error_msg, exc_info=True)
            QMessageBox.critical(self, "导出错误", error_msg)
    
    def _select_industry_stocks(self):
        """选择指定行业的所有股票"""
        selected_items = self.industry_list_widget.selectedItems()
        
        # 如果没有选中任何行业或选中了"全部行业"，则不执行操作
        if not selected_items or any(item.text() == "全部行业" for item in selected_items):
            self.statusBar().showMessage("请先选择具体的行业", 3000)
            return
        
        # 获取选中的行业列表
        selected_industries = []
        for item in selected_items:
            text = item.text()
            if text != "全部行业":
                industry_name = text.split(' (')[0]
                selected_industries.append(industry_name)
        
        # 遍历当前表格中的所有股票，选中匹配行业的股票
        selection_count = 0
        for i in range(self.stock_table.rowCount()):
            code_item = self.stock_table.item(i, 1)  # 代码列
            
            if code_item:
                stock_code = str(code_item.text()).strip()
                stock_industry = self.stock_info_map.get(stock_code, {}).get('industry', '')
                
                # 如果行业匹配，并且不是排除的股票类型
                if (stock_industry in selected_industries and 
                    not (stock_code.startswith('8') or stock_code.startswith('4') or stock_code.startswith('9'))):
                    checkbox = self.stock_table.cellWidget(i, 0)
                    if isinstance(checkbox, QCheckBox):
                        checkbox.setChecked(True)
                        selection_count += 1
        
        # 显示选择结果
        if selection_count > 0:
            industry_names = ', '.join(selected_industries)
            self.statusBar().showMessage(f"已选择 {industry_names} 行业的 {selection_count} 只股票", 5000)
        else:
            self.statusBar().showMessage("当前表格中未找到匹配的股票", 5000)
    
    def _populate_stock_table(self, filtered_stocks=None):
        """填充股票表格"""
        stocks_to_show = filtered_stocks if filtered_stocks is not None else self.available_stocks
        
        # 清空现有表格内容
        self.stock_table.setRowCount(0)
        self.stock_table.setRowCount(len(stocks_to_show))
        
        # 填充表格数据
        for i, stock_code in enumerate(stocks_to_show):
            # 创建复选框
            checkbox = QCheckBox()
            
            # 获取股票名称
            stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
            
            # 设置单元格内容
            self.stock_table.setCellWidget(i, 0, checkbox)
            self.stock_table.setItem(i, 1, QTableWidgetItem(stock_code))
            self.stock_table.setItem(i, 2, QTableWidgetItem(str(stock_name)))

    def _toggle_industry_selection_mode(self, state):
        """切换行业选择模式（单选/多选）"""
        if state == 2:  # Qt.CheckState.Checked
            self.industry_list_widget.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        else:
            self.industry_list_widget.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
            # 切换到单选时，只保留第一个选中项
            selected_items = self.industry_list_widget.selectedItems()
            if selected_items:
                self.industry_list_widget.clearSelection()
                selected_items[0].setSelected(True)

    def _on_industry_selection_changed(self):
        """行业选择变化时的处理"""
        # 检查股票表格是否已经创建
        if not hasattr(self, 'stock_table') or not hasattr(self, 'stock_panel_title'):
            return
            
        selected_items = self.industry_list_widget.selectedItems()
        
        if not selected_items:
            # 没有选择任何行业，显示所有股票
            self._populate_stock_table()
            self.stock_panel_title.setText("股票列表 (全部行业)")
            return
        
        # 获取选中的行业列表
        selected_industries = []
        for item in selected_items:
            text = item.text()
            if text == "全部行业":
                # 选择了"全部行业"，显示所有股票
                self._populate_stock_table()
                self.stock_panel_title.setText("股票列表 (全部行业)")
                return
            else:
                # 提取行业名称（去掉股票数量部分）
                industry_name = text.split(' (')[0]
                selected_industries.append(industry_name)
        
        # 根据选中的行业筛选股票
        filtered_stocks = []
        for stock_code in self.available_stocks:
            stock_industry = self.stock_info_map.get(stock_code, {}).get('industry', '')
            if stock_industry in selected_industries:
                filtered_stocks.append(stock_code)
        
        # 更新股票表格
        self._populate_stock_table(filtered_stocks)
        
        # 更新标题
        if len(selected_industries) == 1:
            self.stock_panel_title.setText(f"股票列表 ({selected_industries[0]})")
        else:
            self.stock_panel_title.setText(f"股票列表 ({len(selected_industries)}个行业)")

    def _filter_stocks_by_industry(self, industry=None):
        """根据行业筛选股票列表"""
        # 如果industry为None或全部行业，显示所有股票
        if industry is None or industry == "-- 全部行业 --":
            # 重置为显示所有股票
            self._filter_stocks()
            return
        
        # 先保存当前选中状态
        checked_states = {}
        for i in range(self.stock_table.rowCount()):
            checkbox = self.stock_table.cellWidget(i, 0)
            if isinstance(checkbox, QCheckBox):
                stock_item = self.stock_table.item(i, 1)  # 代码列
                if stock_item:
                    stock_code = stock_item.text()
                    checked_states[stock_code] = checkbox.isChecked()
        
        # 筛选指定行业的股票
        filtered_stocks = []
        for stock_code in self.available_stocks:
            stock_industry = self.stock_info_map.get(stock_code, {}).get('industry', '')
            # 确保行业类型为字符串，便于比较
            if str(stock_industry).strip() == industry:
                filtered_stocks.append(stock_code)
        
        # 更新表格
        self.stock_table.setRowCount(len(filtered_stocks))
        for i, stock_code in enumerate(filtered_stocks):
            # 创建复选框
            checkbox = QCheckBox()
            checkbox.setChecked(checked_states.get(stock_code, False))
            
            # 获取股票名称和行业
            stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
            stock_industry = self.stock_info_map.get(stock_code, {}).get('industry', '')
            
            # 设置单元格内容
            self.stock_table.setCellWidget(i, 0, checkbox)
            self.stock_table.setItem(i, 1, QTableWidgetItem(stock_code))
            self.stock_table.setItem(i, 2, QTableWidgetItem(str(stock_name)))
            self.stock_table.setItem(i, 3, QTableWidgetItem(str(stock_industry)))
        
        # 显示筛选结果
        self.statusBar().showMessage(f"已筛选 {industry} 行业，找到 {len(filtered_stocks)} 只股票", 5000)

    def _update_trade_details_table(self):
        """更新交易明细表格，包含最大浮盈和交易回撤"""
        try:
            # !!! 重要: 禁用默认排序
            self.trade_details_table.setSortingEnabled(False)
            self.trade_details_table.setRowCount(0)

            row_index = 0
            for stock_code, result in self.multi_results.items():
                trade_log_df = result.get('trade_log')
                if trade_log_df is not None and not trade_log_df.empty:
                    stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
                    stock_display = f"{stock_code} - {stock_name}" if stock_name else stock_code

                    for _, trade in trade_log_df.iterrows():
                        self.trade_details_table.insertRow(row_index)

                        # ... (填充其他列的代码保持不变) ...
                        code_item = QTableWidgetItem(stock_display)
                        
                        # 处理不同格式的交易记录
                        if '买入日期' in trade.index and '卖出日期' in trade.index:
                            # 传统格式：有买入日期和卖出日期字段
                            buy_date_obj = trade['买入日期']
                            sell_date_obj = trade['卖出日期']
                        else:
                            # 新格式：只有日期字段，根据操作类型判断
                            operation = trade.get('操作', '')
                            if operation == '买入':
                                buy_date_obj = trade['日期']
                                sell_date_obj = None  # 买入记录没有卖出日期
                            elif operation in ['卖出', '保证盈利卖出']:
                                buy_date_obj = None  # 卖出记录中没有买入日期，需要从其他地方获取
                                sell_date_obj = trade['日期']
                            else:
                                buy_date_obj = trade.get('日期', None)
                                sell_date_obj = None
                        
                        code_item.setData(Qt.ItemDataRole.UserRole, stock_code)
                        code_item.setData(Qt.ItemDataRole.UserRole + 1, buy_date_obj)
                        code_item.setData(Qt.ItemDataRole.UserRole + 2, sell_date_obj)
                        self.trade_details_table.setItem(row_index, 0, code_item)

                        buy_date_str = buy_date_obj.strftime('%Y-%m-%d') if buy_date_obj is not None and pd.notna(buy_date_obj) else ''
                        self.trade_details_table.setItem(row_index, 1, QTableWidgetItem(buy_date_str))
                        sell_date_str = sell_date_obj.strftime('%Y-%m-%d') if sell_date_obj is not None and pd.notna(sell_date_obj) else ''
                        self.trade_details_table.setItem(row_index, 2, QTableWidgetItem(sell_date_str))
                        
                        # 买入价格 - 新字段
                        buy_price = trade.get('买入价格', trade.get('买入价', 0))
                        if pd.notna(buy_price) and buy_price > 0:
                            buy_price_item = NumericTableItem(float(buy_price), f"{float(buy_price):.2f}")
                            buy_price_item.setForeground(QColor('darkBlue'))
                        else:
                            buy_price_item = QTableWidgetItem("N/A")
                            buy_price_item.setForeground(QColor('gray'))
                        self.trade_details_table.setItem(row_index, 3, buy_price_item)
                        
                        # 保盈天数
                        profit_guarantee_days = int(trade.get('保盈天数', 0)) if pd.notna(trade.get('保盈天数', 0)) else 0
                        profit_days_item = NumericTableItem(profit_guarantee_days, str(profit_guarantee_days))
                        if profit_guarantee_days > 0:
                            profit_days_item.setForeground(QColor('orange'))  # 橙色表示触发了保证盈利
                        else:
                            profit_days_item.setForeground(QColor('gray'))   # 灰色表示未触发
                        self.trade_details_table.setItem(row_index, 4, profit_days_item)
                        
                        # 清仓天数（原持仓天数）
                        total_days = int(trade.get('清仓天数', trade.get('持仓天数', 0))) if pd.notna(trade.get('清仓天数', trade.get('持仓天数', 0))) else 0
                        total_days_item = NumericTableItem(total_days, str(total_days))
                        self.trade_details_table.setItem(row_index, 5, total_days_item)
                        
                        return_pct = trade.get('交易收益率(%)', 0) if pd.notna(trade.get('交易收益率(%)', 0)) else 0
                        return_item = NumericTableItem(return_pct, force_integer_display=True)
                        if return_pct > 0: return_item.setForeground(QColor('red'))
                        elif return_pct < 0: return_item.setForeground(QColor('green'))
                        self.trade_details_table.setItem(row_index, 6, return_item)
                        
                        # 股票涨幅(%) - 买入当天的收盘涨幅
                        daily_change_pct = None
                        
                        # 尝试从交易记录中获取
                        daily_change_pct = trade.get('DAILY_RETURN', trade.get('当日涨跌幅(%)', trade.get('涨跌幅(%)', None)))
                        
                        # 如果交易记录中没有，尝试从原始股价数据中获取
                        if pd.isna(daily_change_pct) and buy_date_obj is not None:
                            try:
                                # 获取该股票的原始数据
                                stock_result = self.multi_results.get(stock_code)
                                if stock_result and hasattr(self, 'backtest_system'):
                                    stock_data = self.backtest_system.load_stock_data(stock_code)
                                    if stock_data is not None and 'DAILY_RETURN' in stock_data.columns:
                                        # 找到买入日期对应的DAILY_RETURN
                                        buy_date_key = pd.Timestamp(buy_date_obj).strftime('%Y-%m-%d')
                                        if buy_date_key in stock_data.index.strftime('%Y-%m-%d'):
                                            matching_rows = stock_data[stock_data.index.strftime('%Y-%m-%d') == buy_date_key]
                                            if not matching_rows.empty:
                                                daily_change_pct = matching_rows['DAILY_RETURN'].iloc[0]
                            except Exception as e:
                                logger.debug(f"获取{stock_code}买入日期{buy_date_obj}的DAILY_RETURN失败: {e}")
                        
                        if pd.notna(daily_change_pct):
                            try:
                                daily_change_value = float(daily_change_pct)
                                price_change_item = NumericTableItem(daily_change_value, f"{daily_change_value:.2f}%")
                                if daily_change_value > 0:
                                    price_change_item.setForeground(QColor('red'))  # 上涨红色
                                elif daily_change_value < 0:
                                    price_change_item.setForeground(QColor('green'))  # 下跌绿色
                                else:
                                    price_change_item.setForeground(QColor('gray'))  # 平盘灰色
                            except (ValueError, TypeError):
                                price_change_item = QTableWidgetItem("N/A")
                                price_change_item.setForeground(QColor('gray'))
                        else:
                            price_change_item = QTableWidgetItem("N/A")
                            price_change_item.setForeground(QColor('gray'))
                        self.trade_details_table.setItem(row_index, 7, price_change_item)

                        # 开盘涨幅(%) - 买入当天的开盘涨幅
                        open_change_pct = None
                        
                        # 尝试从交易记录中获取
                        open_change_pct = trade.get('OPEN_RETURN', None)
                        
                        # 如果交易记录中没有，尝试从原始股价数据中获取
                        if pd.isna(open_change_pct) and buy_date_obj is not None:
                            try:
                                # 获取该股票的原始数据
                                stock_result = self.multi_results.get(stock_code)
                                if stock_result and hasattr(self, 'backtest_system'):
                                    stock_data = self.backtest_system.load_stock_data(stock_code)
                                    if stock_data is not None and 'OPEN_RETURN' in stock_data.columns:
                                        # 找到买入日期对应的OPEN_RETURN
                                        buy_date_key = pd.Timestamp(buy_date_obj).strftime('%Y-%m-%d')
                                        if buy_date_key in stock_data.index.strftime('%Y-%m-%d'):
                                            matching_rows = stock_data[stock_data.index.strftime('%Y-%m-%d') == buy_date_key]
                                            if not matching_rows.empty:
                                                open_change_pct = matching_rows['OPEN_RETURN'].iloc[0]
                            except Exception as e:
                                logger.debug(f"获取{stock_code}买入日期{buy_date_obj}的OPEN_RETURN失败: {e}")
                        
                        if pd.notna(open_change_pct):
                            try:
                                open_change_value = float(open_change_pct)
                                open_change_item = NumericTableItem(open_change_value, f"{open_change_value:.2f}%")
                                if open_change_value > 0:
                                    open_change_item.setForeground(QColor('red'))  # 上涨红色
                                elif open_change_value < 0:
                                    open_change_item.setForeground(QColor('green'))  # 下跌绿色
                                else:
                                    open_change_item.setForeground(QColor('gray'))  # 平盘灰色
                            except (ValueError, TypeError):
                                open_change_item = QTableWidgetItem("N/A")
                                open_change_item.setForeground(QColor('gray'))
                        else:
                            open_change_item = QTableWidgetItem("N/A")
                            open_change_item.setForeground(QColor('gray'))
                        self.trade_details_table.setItem(row_index, 8, open_change_item)


                        # 最大浮盈(%) - 显式转换为 float 并添加日志
                        max_gain_pct_raw = trade.get('最大浮盈(%)', 0) if pd.notna(trade.get('最大浮盈(%)', 0)) else 0
                        try:
                            # 确保用于排序的值是 float 类型
                            max_gain_pct = float(max_gain_pct_raw)
                            # 记录转换结果，方便调试
                            logger.debug(f"Row {row_index}, Stock {stock_code}: Max Gain Raw='{max_gain_pct_raw}', Float='{max_gain_pct}', Type={type(max_gain_pct)}")
                        except (ValueError, TypeError) as e:
                            logger.warning(f"Row {row_index}, Stock {stock_code}: 无法将最大浮盈 '{max_gain_pct_raw}' 转换为 float: {e}. 使用 0 代替。")
                            max_gain_pct = 0.0 # 如果转换失败，则默认为 0

                        max_gain_item = NumericTableItem(max_gain_pct, force_integer_display=True) # 使用转换后的 float 值创建 Item
                        max_gain_item.setForeground(QColor('orange'))
                        self.trade_details_table.setItem(row_index, 9, max_gain_item)

                        # 交易回撤(%) - 同样处理 (虽然未报告问题，但保持一致性)
                        intra_drawdown_pct_raw = trade.get('交易回撤(%)', 0) if pd.notna(trade.get('交易回撤(%)', 0)) else 0
                        try:
                            intra_drawdown_pct = float(intra_drawdown_pct_raw)
                            logger.debug(f"Row {row_index}, Stock {stock_code}: Intra Drawdown Raw='{intra_drawdown_pct_raw}', Float='{intra_drawdown_pct}', Type={type(intra_drawdown_pct)}")
                        except (ValueError, TypeError) as e:
                            logger.warning(f"Row {row_index}, Stock {stock_code}: 无法将交易回撤 '{intra_drawdown_pct_raw}' 转换为 float: {e}. 使用 0 代替。")
                            intra_drawdown_pct = 0.0

                        intra_drawdown_item = NumericTableItem(intra_drawdown_pct, force_integer_display=True)
                        intra_drawdown_item.setForeground(QColor('purple'))
                        self.trade_details_table.setItem(row_index, 10, intra_drawdown_item)

                        # 最大本金亏损幅度(%) - 同样处理
                        max_loss_pct_raw = trade.get('最大本金亏损幅度(%)', 0) # 使用 .get() 避免 KeyError
                        try:
                            max_loss_pct = float(max_loss_pct_raw)
                            logger.debug(f"Row {row_index}, Stock {stock_code}: Max Loss Raw='{max_loss_pct_raw}', Float='{max_loss_pct}', Type={type(max_loss_pct)}")
                        except (ValueError, TypeError) as e:
                            logger.warning(f"Row {row_index}, Stock {stock_code}: 无法将最大本金亏损 '{max_loss_pct_raw}' 转换为 float: {e}. 使用 0 代替。")
                            max_loss_pct = 0.0

                        max_loss_item = NumericTableItem(max_loss_pct) # 移除 force_integer_display=True
                        max_loss_item.setForeground(QColor('darkGreen')) # 使用深绿色以便区分
                        self.trade_details_table.setItem(row_index, 11, max_loss_item)

                        # 卖出比例(%) - 新字段
                        sell_ratio_raw = trade.get('卖出比例(%)', 100.0) # 默认100%
                        try:
                            sell_ratio = float(sell_ratio_raw)
                        except (ValueError, TypeError):
                            sell_ratio = 100.0
                        
                        sell_ratio_item = NumericTableItem(sell_ratio)
                        if sell_ratio < 100:
                            sell_ratio_item.setForeground(QColor('orange'))  # 部分卖出用橙色标记
                        self.trade_details_table.setItem(row_index, 12, sell_ratio_item)

                        # 保证盈利价格 - 新字段
                        profit_guarantee_price_raw = trade.get('保证盈利价格', 0.0)
                        try:
                            profit_guarantee_price = float(profit_guarantee_price_raw)
                        except (ValueError, TypeError):
                            profit_guarantee_price = 0.0
                        
                        if profit_guarantee_price > 0:
                            profit_price_item = NumericTableItem(profit_guarantee_price, f"{profit_guarantee_price:.2f}")
                            profit_price_item.setForeground(QColor('blue'))  # 保证盈利价格用蓝色标记
                        else:
                            profit_price_item = QTableWidgetItem("N/A")
                            profit_price_item.setForeground(QColor('gray'))
                        self.trade_details_table.setItem(row_index, 13, profit_price_item)

                        # 交易过程 - 新字段，显示完整的交易流程
                        sell_reason_raw = trade.get('卖出原因', '')
                        sell_reason = str(sell_reason_raw) if sell_reason_raw is not None and pd.notna(sell_reason_raw) else ''
                        if " → " in sell_reason:
                            # 高级策略的多阶段交易过程
                            trade_process_item = QTableWidgetItem(sell_reason)
                            trade_process_item.setForeground(QColor('darkBlue'))
                            trade_process_item.setToolTip(sell_reason)  # 设置鼠标悬停提示
                        else:
                            # 简单的单阶段交易
                            trade_process_item = QTableWidgetItem(sell_reason)
                            trade_process_item.setForeground(QColor('black'))
                        self.trade_details_table.setItem(row_index, 14, trade_process_item)

                        row_index += 1

            self.trade_details_table.resizeColumnsToContents()
            # 恢复排序功能，以便显示排序箭头
            self.trade_details_table.setSortingEnabled(True)

        except Exception as e:
            logger.error(f"更新交易明细表格时出错: {str(e)}", exc_info=True)

    def _on_trade_details_selected(self):
        """处理交易明细表格选择变化，高亮对应收益曲线段"""
        # --- 添加开始 ---
        try: # 包裹在 try...except 中更安全
            logger.info("交易明细表格选择变化事件触发") # Debug log
        # --- 添加开始 ---
            selected_items = self.trade_details_table.selectedItems()
            if not selected_items:
                logger.warning("无选中项") # Debug log
                return

            # 获取选中行的第一列（我们在这里存储了数据）
            # QTableWidget选择可能返回多个单元格，我们只需要一行的信息，取第一个即可
            selected_row = selected_items[0].row()
            first_item = self.trade_details_table.item(selected_row, 0)
            if not first_item:
                logger.warning(f"无法获取行 {selected_row} 的第一列项目") # Debug log
                return

            # 提取存储的数据
            stock_code = first_item.data(Qt.ItemDataRole.UserRole)
            buy_date = first_item.data(Qt.ItemDataRole.UserRole + 1)
            sell_date = first_item.data(Qt.ItemDataRole.UserRole + 2)
            # --- 添加开始 ---
            logger.debug(f"从单元格获取原始数据: code={stock_code}, buy={buy_date} (type: {type(buy_date)}), sell={sell_date} (type: {type(sell_date)})") # Debug log
            # --- 添加结束 ---

            if not stock_code or buy_date is None or sell_date is None: # Check for None explicitly
                logger.warning("无法从表格单元格获取完整的交易信息 (代码或日期为空)")
                return

            # 确保日期是 pandas Timestamp 或 datetime 对象
            try:
                # Make sure they are valid datetime objects before conversion
                # --- 修改开始 ---
                # 检查是否已经是所需类型，如果不是则转换
                if not isinstance(buy_date, (datetime, pd.Timestamp)):
                     logger.debug(f"转换 buy_date 类型: {type(buy_date)}")
                     buy_date = pd.to_datetime(buy_date)
                if not isinstance(sell_date, (datetime, pd.Timestamp)):
                     logger.debug(f"转换 sell_date 类型: {type(sell_date)}")
                     sell_date = pd.to_datetime(sell_date)
                logger.debug(f"转换后日期: buy={buy_date}, sell={sell_date}") # Debug log
                # --- 修改结束 ---
            except Exception as e:
                logger.error(f"转换日期时出错: {e}", exc_info=True)
                return

            logger.info(f"交易明细选中: {stock_code}, 买入: {buy_date}, 卖出: {sell_date}")

            # 调用高亮函数 (即使它现在可能还不存在)
            # 我们将在下一步添加这个函数
            if hasattr(self, '_highlight_trade_segment_on_chart'):
                 # --- 添加开始 ---
                 logger.debug("调用 _highlight_trade_segment_on_chart") # Debug log
                 # --- 添加结束 ---
                 self._highlight_trade_segment_on_chart(stock_code, buy_date, sell_date)
            else:
                 logger.warning("_highlight_trade_segment_on_chart 方法尚未定义")
        # --- 添加开始 ---
        except Exception as e:
             logger.error(f"_on_trade_details_selected 执行时发生意外错误: {e}", exc_info=True)
        # --- 添加结束 ---

    def _highlight_trade_segment_on_chart(self, stock_code, buy_date, sell_date):
        """在收益曲线图上高亮显示指定股票的交易区间"""
        if not hasattr(self, 'chart_ax') or not hasattr(self, 'line_stock_map'):
            logger.warning("图表或曲线映射尚未初始化")
            return

        # 清除之前的高亮 (调用将在下一步添加的函数)
        if hasattr(self, '_clear_previous_highlight'):
            self._clear_previous_highlight()
        else:
            logger.warning("_clear_previous_highlight 方法尚未定义")

        # 查找对应股票的曲线
        target_line = None
        stock_data = None
        for line, info in self.line_stock_map.items():
            if info['code'] == stock_code:
                target_line = line
                stock_data = info
                break

        if not target_line or not stock_data:
            logger.warning(f"未找到股票 {stock_code} 的曲线数据")
            return

        dates = stock_data.get('dates')
        x_values = stock_data.get('x_values')
        y_values = stock_data.get('values')

        # ... (省略检查 dates, x_values, y_values 是否为空的代码) ...
        
        start_indices = -1
        end_indices = -1
        try:
            # ... (省略 searchsorted 和索引调整的代码) ...
            dates_np = np.array(pd.to_datetime(dates)) # 确保是 datetime64
            buy_dt64 = np.datetime64(buy_date)
            sell_dt64 = np.datetime64(sell_date)
            start_indices = np.searchsorted(dates_np, buy_dt64, side='left')
            end_indices = np.searchsorted(dates_np, sell_dt64, side='left')
            # Clamp and adjust indices...
            start_indices = np.clip(start_indices, 0, len(dates_np) - 1)
            end_indices = np.clip(end_indices, 0, len(dates_np) - 1)
            if start_indices > end_indices:
                 start_indices, end_indices = end_indices, start_indices
            end_indices = min(end_indices + 1, len(dates_np))

        except Exception as e:
            logger.error(f"查找日期索引时出错: {e}", exc_info=True)
            return
            
        # --- 手动添加打印语句 ---
        print(f"--- Debug Highlight ---")
        print(f"Stock: {stock_code}")
        print(f"Buy Date: {buy_date}, Sell Date: {sell_date}")
        print(f"Stock Dates Range: {dates[0]} to {dates[-1]}")
        print(f"Calculated Indices: start={start_indices}, end={end_indices}")
        print(f"Data Lengths: dates={len(dates)}, x_values={len(x_values)}, y_values={len(y_values)}")
        print(f"Attempting slice: x[{start_indices}:{end_indices}], y[{start_indices}:{end_indices}]")
        # --- 打印结束 ---

        # 提取交易区间的 x 和 y 值
        if start_indices >= end_indices or start_indices >= len(x_values) or end_indices > len(x_values): # 增加更严格的边界检查
            logger.warning(f"计算出的索引无效或越界: start={start_indices}, end={end_indices}, x_len={len(x_values)}")
            segment_x = []
            segment_y = []
        else:
            segment_x = x_values[start_indices:end_indices]
            segment_y = y_values[start_indices:end_indices]
            
        if len(segment_x) == 0 or len(segment_y) == 0:
             logger.warning("未能提取有效的交易区间数据点")
             # --- 添加打印 ---
             print(f"Segment extraction failed.")
             # --- 打印结束 ---
             return
             
        # --- 添加打印 ---
        print(f"Extracted segment length: {len(segment_x)}")
        # --- 打印结束 ---

        # 绘制高亮线段
        highlight_line, = self.chart_ax.plot(segment_x, segment_y,
                                             color='orange', # 使用亮绿色高亮
                                             linewidth=3.0, # 比普通线粗一点
                                             # marker='o', # 在数据点加圆圈标记 (可选)
                                             # markersize=4,
                                             linestyle='-',
                                             zorder=10) # 确保在最上层

        # 添加起点和终点标记
        start_marker = None
        end_marker = None
        if len(segment_x) > 0:
             start_marker = self.chart_ax.plot(segment_x[0], segment_y[0],
                                               marker='^', color='red', markersize=8, zorder=11, label='买入点')[0]
             end_marker = self.chart_ax.plot(segment_x[-1], segment_y[-1],
                                             marker='v', color='green', markersize=8, zorder=11, label='卖出点')[0]

        # 存储高亮元素以便后续清除
        self._current_highlight_elements = [highlight_line]
        if start_marker: self._current_highlight_elements.append(start_marker)
        if end_marker: self._current_highlight_elements.append(end_marker)

        # 可选：将其他曲线变暗淡
        for line in self.line_stock_map:
             if line != target_line:
                  line.set_alpha(0.3)
             else:
                  line.set_alpha(0.6) # 被选中的主曲线也稍微降低透明度

        # 更新画布
        self.canvas.draw()

    def _clear_previous_highlight(self):
        """清除上一次的高亮线段和标记"""
        logger.debug("开始清除之前的高亮...") # Debug log
        if hasattr(self, '_current_highlight_elements') and self._current_highlight_elements:
            logger.debug(f"待清除元素: {self._current_highlight_elements}") # Debug log
            elements_to_remove = list(self._current_highlight_elements) # Iterate over a copy
            self._current_highlight_elements = [] # Clear the list immediately

            for i, element in enumerate(elements_to_remove):
                logger.debug(f"尝试移除元素 {i}: {element} (类型: {type(element)})") # Debug log - 添加了右括号
                if element is None:
                    logger.warning(f"跳过 None 元素 {i}")
                    continue
                try:
                    # Check if it's a valid artist with a remove method
                    if hasattr(element, 'remove') and callable(element.remove) and hasattr(element, 'axes') and element.axes:
                        element.remove()
                        logger.debug(f"成功移除元素 {i}") # Debug log
                    else:
                         logger.warning(f"元素 {i} ({type(element)}) 没有有效的 remove 方法或已不在 axes 上")

                except NotImplementedError as nie:
                     logger.error(f"移除元素 {i} ({type(element)}) 时发生 NotImplementedError: {nie}", exc_info=False) # Don't need full traceback for this common error
                except ValueError:
                    logger.warning(f"移除元素 {i} ({type(element)}) 时发生 ValueError (可能已移除)")
                    pass # 元素可能已被移除或无效
                except AttributeError as ae:
                     logger.error(f"移除元素 {i} ({type(element)}) 时发生 AttributeError: {ae}")
                     pass # 元素可能不是有效的 matplotlib artist
                except Exception as e:
                     logger.error(f"移除元素 {i} ({type(element)}) 时发生未知错误: {e}", exc_info=True)
        else:
             logger.debug("没有需要清除的高亮元素") # Debug log

        # 恢复所有曲线的透明度
        if hasattr(self, 'line_stock_map'):
            for line in self.line_stock_map:
                try:
                     line.set_alpha(1.0) # 恢复完全不透明
                except AttributeError:
                     pass # 对象可能不是有效的 Line2D

        # 尝试移除可能存在的买卖点图例 (如果之前添加了)
        # if hasattr(self, 'chart_ax') and self.chart_ax.get_legend():
        #     handles, labels = self.chart_ax.get_legend_handles_labels()
        #     filtered_handles = [h for h, l in zip(handles, labels) if l not in ('买入点', '卖出点')]
        #     filtered_labels = [l for l in labels if l not in ('买入点', '卖出点')]
        #     if filtered_handles:
        #         self.chart_ax.legend(filtered_handles, filtered_labels, loc='upper left')
        #     else:
        #         self.chart_ax.get_legend().remove()

        # 重绘一次以确保清除生效 (如果需要立即看到效果)
        # if hasattr(self, 'canvas'):
        #     self.canvas.draw()

    def _handle_table_sort(self, table: QTableWidget, logicalIndex: int):
        """
        处理表格排序请求，优先使用降序，并在排序后滚动到顶部。
        """
        try:
            header = table.horizontalHeader()
            current_order = header.sortIndicatorOrder()
            current_section = header.sortIndicatorSection()

            # 默认新排序为降序
            new_order = Qt.SortOrder.DescendingOrder

            # 如果点击的是当前已按降序排序的列，则切换为升序
            if current_section == logicalIndex and current_order == Qt.SortOrder.DescendingOrder:
                new_order = Qt.SortOrder.AscendingOrder

            # 执行排序
            table.sortByColumn(logicalIndex, new_order)

            # 滚动到顶部
            table.scrollToTop()
            logger.debug(f"表格 {table.objectName() if table.objectName() else 'UnnamedTable'} 按列 {logicalIndex} 排序，顺序: {new_order}, 已滚动到顶部")

        except Exception as e:
            logger.error(f"处理表格排序时出错: {e}", exc_info=True)

    def _update_backtest_report(self):
        """更新策略回测报告"""
        try:
            if not self.multi_results:
                self.backtest_report_text.clear()
                return
            
            logger.info(f"开始更新回测报告，共有 {len(self.multi_results)} 个股票结果")
            
            # 计算汇总统计数据
            total_trades = 0
            total_winning_trades = 0
            total_profits = []
            total_losses = []
            all_returns = []
            
            for stock_code, result in self.multi_results.items():
                # 累计交易次数
                trades = result.get('total_trades', 0)
                total_trades += trades
                
                # 累计盈利次数
                winning_trades = result.get('winning_trades', 0)
                total_winning_trades += winning_trades
                
                # 收集收益率数据
                total_return = result.get('total_return', 0)
                if total_return != 0:  # 只统计有交易的股票
                    all_returns.append(total_return)
                
                # 收集每笔交易的盈亏数据 - 从trade_log_df获取
                trade_log_df = result.get('trade_log')
                if trade_log_df is not None and not trade_log_df.empty:
                    logger.info(f"股票 {stock_code} 有 {len(trade_log_df)} 笔交易，列名: {list(trade_log_df.columns)}")
                    for _, trade_row in trade_log_df.iterrows():
                        trade_return = trade_row.get('交易收益率(%)', 0)
                        # 转换百分比到小数形式
                        if pd.notna(trade_return) and trade_return != 0:
                            trade_return_decimal = trade_return / 100.0  # 转换为小数形式
                            if trade_return > 0:
                                total_profits.append(trade_return_decimal)
                            elif trade_return < 0:
                                total_losses.append(trade_return_decimal)
                else:
                    logger.info(f"股票 {stock_code} 没有trade_log数据或为空")
            
            # 计算关键指标
            win_rate = (total_winning_trades / total_trades * 100) if total_trades > 0 else 0
            avg_profit = np.mean(total_profits) * 100 if total_profits else 0
            avg_loss = abs(np.mean(total_losses)) * 100 if total_losses else 0
            profit_loss_ratio = (avg_profit / avg_loss) if avg_loss > 0 else 0
            
            logger.info(f"盈亏统计: 盈利交易 {len(total_profits)} 笔, 亏损交易 {len(total_losses)} 笔")
            logger.info(f"平均盈利: {avg_profit:.2f}%, 平均亏损: {avg_loss:.2f}%")
            
            # 计算策略整体收益率统计
            if all_returns:
                strategy_return = np.mean(all_returns) * 100  # 平均收益率
                positive_returns = [r for r in all_returns if r > 0]
                strategy_win_rate = len(positive_returns) / len(all_returns) * 100
            else:
                strategy_return = 0
                strategy_win_rate = 0
            
            # 生成报告文本
            report_text = f"""
═══════════════════════════════════════
            策略回测报告汇总
═══════════════════════════════════════

📊 交易统计
───────────────────────────────────────
▪ 总交易次数:        {total_trades:,} 笔
▪ 盈利交易次数:      {total_winning_trades:,} 笔
▪ 亏损交易次数:      {total_trades - total_winning_trades:,} 笔
▪ 交易胜率:          {win_rate:.2f}%

💰 盈亏分析
───────────────────────────────────────
▪ 平均单笔盈利:      {avg_profit:.2f}%
▪ 平均单笔亏损:      {avg_loss:.2f}%
▪ 盈亏比:            {profit_loss_ratio:.2f}
▪ 期望收益:          {win_rate * avg_profit / 100 - (100 - win_rate) * avg_loss / 10000:.2f}%

🎯 策略表现
───────────────────────────────────────
▪ 参与回测股票:      {len(self.multi_results):,} 只
▪ 有交易股票:        {len(all_returns):,} 只  
▪ 策略平均收益率:    {strategy_return:.2f}%
▪ 策略股票胜率:      {strategy_win_rate:.2f}%

═══════════════════════════════════════
            """
            
            self.backtest_report_text.setText(report_text.strip())
            
        except Exception as e:
            logger.error(f"更新回测报告时出错: {str(e)}", exc_info=True)
            self.backtest_report_text.setText(f"生成报告时出错: {str(e)}")

    def _calculate_strategy_daily_returns(self):
        """计算策略的日度累计收益率（填补交易日空白）"""
        try:
            if not self.multi_results:
                return None, None
            
            logger.info("开始计算策略日度收益率")
            
            # 收集所有交易的买入日期和收益率
            daily_returns = {}  # 日期 -> 当日收益率列表
            
            for stock_code, result in self.multi_results.items():
                # 从trade_log_df获取交易数据
                trade_log_df = result.get('trade_log')
                if trade_log_df is not None and not trade_log_df.empty:
                    for _, trade_row in trade_log_df.iterrows():
                        buy_date = trade_row.get('买入日期')
                        trade_return = trade_row.get('交易收益率(%)', 0)
                        
                        if buy_date is not None and pd.notna(buy_date) and pd.notna(trade_return):
                            # 确保日期格式一致
                            try:
                                if hasattr(buy_date, 'date'):
                                    buy_date = buy_date.date()
                                elif isinstance(buy_date, str):
                                    buy_date = pd.to_datetime(buy_date).date()
                                else:
                                    continue
                            except:
                                continue
                            
                            if buy_date not in daily_returns:
                                daily_returns[buy_date] = []
                            
                            # 转换百分比收益率为小数形式
                            try:
                                trade_return_decimal = float(trade_return) / 100.0
                                daily_returns[buy_date].append(trade_return_decimal)
                            except:
                                continue
            
            if not daily_returns:
                logger.info("没有找到日度收益数据")
                return None, None
            
            logger.info(f"收集到 {len(daily_returns)} 个交易日的收益数据")
            
            # 获取开始和结束日期
            trade_dates = sorted(daily_returns.keys())
            start_date = trade_dates[0]
            end_date = trade_dates[-1]
            
            # 获取真正的交易日历
            from datetime import datetime, timedelta
            try:
                # 导入数据加载器获取交易日历
                try:
                    import akshare as ak
                    trading_dates_list = ak.tool_trade_date_hist_sina()
                    if trading_dates_list is not None and not trading_dates_list.empty:
                        trading_dates_list = pd.to_datetime(trading_dates_list['trade_date']).tolist()
                    else:
                        trading_dates_list = None
                except Exception:
                    trading_dates_list = None
                
                if trading_dates_list:
                    # 转换为date对象并过滤日期范围
                    all_dates = []
                    for dt in trading_dates_list:
                        if hasattr(dt, 'date'):
                            trade_date = dt.date()
                        else:
                            trade_date = pd.to_datetime(dt).date()
                        
                        if start_date <= trade_date <= end_date:
                            all_dates.append(trade_date)
                    
                    all_dates.sort()
                else:
                    # 如果获取交易日历失败，回退到工作日逻辑
                    logger.warning("获取交易日历失败，使用工作日替代")
                    all_dates = []
                    current_date = start_date
                    while current_date <= end_date:
                        if current_date.weekday() < 5:
                            all_dates.append(current_date)
                        current_date += timedelta(days=1)
            except Exception as e:
                logger.warning(f"获取交易日历出错: {e}，使用工作日替代")
                # 回退到工作日逻辑
                all_dates = []
                current_date = start_date
                while current_date <= end_date:
                    if current_date.weekday() < 5:
                        all_dates.append(current_date)
                    current_date += timedelta(days=1)
            
            # 计算每日收益率和累计收益率（填补空白交易日）
            dates = []
            daily_return_values = []
            cumulative_returns = []
            
            cumulative_return = 0.0  # 累计收益率
            
            for date in all_dates:
                if date in daily_returns:
                    # 当日有交易：计算当日收益率
                    day_return = sum(daily_returns[date])
                    cumulative_return = cumulative_return + day_return
                else:
                    # 当日无交易：收益率为0，累计收益率保持不变
                    day_return = 0.0
                
                dates.append(date)
                daily_return_values.append(day_return)
                cumulative_returns.append(cumulative_return)
            
            return dates, cumulative_returns
            
        except Exception as e:
            logger.error(f"计算策略日度收益率时出错: {str(e)}", exc_info=True)
            return None, None

    def _calculate_strategy_daily_returns_only(self):
        """计算策略的每日收益率（非累计）"""
        try:
            if not self.multi_results:
                return None, None
            
            logger.info("开始计算策略每日收益率")
            
            # 收集所有交易的日度收益
            daily_returns = {}  # {date: [return1, return2, ...]}
            
            for result in self.multi_results.values():
                try:
                    stock_code = result.get('stock_code', '')
                    # 从trade_log DataFrame获取交易数据
                    trade_log_df = result.get('trade_log')
                    
                    if trade_log_df is not None and not trade_log_df.empty:
                        for _, trade_row in trade_log_df.iterrows():
                            # 使用买入日期作为日期
                            buy_date = None
                            for col in ['买入日期', 'buy_date', '开仓日期']:
                                if col in trade_row.index and pd.notna(trade_row[col]):
                                    buy_date = trade_row[col]
                                    break
                            
                            if buy_date:
                                if isinstance(buy_date, str):
                                    buy_date = pd.to_datetime(buy_date).date()
                                elif hasattr(buy_date, 'date'):
                                    buy_date = buy_date.date()
                                
                                # 获取交易收益率（可能的列名）
                                return_rate = None
                                for col in ['交易收益率(%)', 'return_rate', '收益率']:
                                    if col in trade_row.index and pd.notna(trade_row[col]):
                                        return_rate = trade_row[col]
                                        break
                                
                                if return_rate is not None:
                                    # 如果是百分比形式，转换为小数
                                    if isinstance(return_rate, str) and '%' in return_rate:
                                        return_rate = float(return_rate.replace('%', '')) / 100
                                    else:
                                        # 假设数据库中存储的是百分比数值（如5表示5%，-2表示-2%）
                                        return_rate = return_rate / 100
                                    
                                    if buy_date not in daily_returns:
                                        daily_returns[buy_date] = []
                                    daily_returns[buy_date].append(return_rate)
                        
                except Exception as e:
                    logger.warning(f"处理股票 {result.get('stock_code', '')} 的交易数据时出错: {str(e)}")
                    continue
            
            if not daily_returns:
                logger.warning("没有找到有效的交易数据")
                return None, None
            
            logger.info(f"收集到 {len(daily_returns)} 个交易日的收益数据")
            
            # 获取日期范围：从最早到最晚的交易日期
            all_dates = sorted(daily_returns.keys())
            start_date = min(all_dates)
            end_date = max(all_dates)
            
            # 获取真正的交易日历
            from datetime import timedelta
            try:
                # 导入数据加载器获取交易日历
                try:
                    import akshare as ak
                    trading_dates_list = ak.tool_trade_date_hist_sina()
                    if trading_dates_list is not None and not trading_dates_list.empty:
                        trading_dates_list = pd.to_datetime(trading_dates_list['trade_date']).tolist()
                    else:
                        trading_dates_list = None
                except Exception:
                    trading_dates_list = None
                
                if trading_dates_list:
                    # 转换为date对象并过滤日期范围
                    all_trading_dates = []
                    for dt in trading_dates_list:
                        if hasattr(dt, 'date'):
                            trade_date = dt.date()
                        else:
                            trade_date = pd.to_datetime(dt).date()
                        
                        if start_date <= trade_date <= end_date:
                            all_trading_dates.append(trade_date)
                    
                    all_trading_dates.sort()
                else:
                    # 如果获取交易日历失败，回退到工作日逻辑
                    logger.warning("获取交易日历失败，使用工作日替代")
                    all_trading_dates = []
                    current_date = start_date
                    while current_date <= end_date:
                        if current_date.weekday() < 5:
                            all_trading_dates.append(current_date)
                        current_date += timedelta(days=1)
            except Exception as e:
                logger.warning(f"获取交易日历出错: {e}，使用工作日替代")
                # 回退到工作日逻辑
                all_trading_dates = []
                current_date = start_date
                while current_date <= end_date:
                    if current_date.weekday() < 5:
                        all_trading_dates.append(current_date)
                    current_date += timedelta(days=1)
            
            # 生成交易日序列
            dates = []
            daily_return_values = []
            
            for current_date in all_trading_dates:
                dates.append(current_date)
                # 如果当日有交易，使用实际收益率；否则为0
                if current_date in daily_returns:
                    day_return = sum(daily_returns[current_date])
                else:
                    day_return = 0.0
                daily_return_values.append(day_return)
            
            return dates, daily_return_values
            
        except Exception as e:
            logger.error(f"计算策略每日收益率时出错: {str(e)}", exc_info=True)
            return None, None

    def _export_trade_details(self):
        """导出交易明细表格为CSV文件"""
        try:
            row_count = self.trade_details_table.rowCount()
            col_count = self.trade_details_table.columnCount()
            if row_count == 0:
                QMessageBox.warning(self, "导出交易明细", "没有交易明细可导出")
                return

            # 弹出文件保存对话框
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出交易明细", "", "CSV文件 (*.csv);;所有文件 (*)"
            )
            if not file_path:
                return  # 用户取消

            # 获取表头
            headers = [self.trade_details_table.horizontalHeaderItem(i).text() for i in range(col_count)]
            data = []
            for row in range(row_count):
                row_data = []
                for col in range(col_count):
                    item = self.trade_details_table.item(row, col)
                    if item is not None:
                        row_data.append(item.text())
                    else:
                        row_data.append("")
                data.append(row_data)
            # 用pandas导出
            df = pd.DataFrame(data, columns=headers)
            df.to_csv(file_path, index=False, encoding="utf-8-sig")
            self.statusBar().showMessage(f"成功导出交易明细到: {file_path}", 5000)
        except Exception as e:
            logger.error(f"导出交易明细时发生错误: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出交易明细时发生错误: {str(e)}")
    
    def _export_daily_returns(self):
        """导出策略每日收益率为CSV文件"""
        try:
            # 获取每日收益率数据
            dates, daily_returns = self._calculate_strategy_daily_returns_only()
            
            if dates is None or daily_returns is None or len(dates) == 0:
                QMessageBox.warning(self, "导出每日收益率", "没有每日收益率数据可导出")
                return
            
            # 创建文件选择对话框
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出每日收益率", "", "CSV文件 (*.csv);;所有文件 (*)"
            )
            
            if not file_path:
                return  # 用户取消了导出
            
            # 准备导出数据
            export_data = []
            for i, (date, return_rate) in enumerate(zip(dates, daily_returns)):
                # 格式化日期
                date_str = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)
                
                # 将收益率转换为百分比
                return_pct = return_rate * 100
                
                # 创建行数据
                row_data = {
                    "日期": date_str,
                    "每日收益率(%)": round(return_pct, 4),  # 保留4位小数
                    "每日收益率(小数)": round(return_rate, 6)  # 小数形式，保留6位小数
                }
                export_data.append(row_data)
            
            # 创建DataFrame并导出为CSV
            df = pd.DataFrame(export_data)
            df.to_csv(file_path, index=False, encoding="utf-8-sig")
            
            # 显示成功消息
            self.statusBar().showMessage(f"成功导出每日收益率到: {file_path}，共{len(export_data)}条记录", 5000)
            QMessageBox.information(self, "导出成功", f"成功导出{len(export_data)}条每日收益率记录到:\n{file_path}")
            
        except Exception as e:
            logger.error(f"导出每日收益率时发生错误: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出每日收益率时发生错误: {str(e)}")
    
    def _on_trade_details_double_clicked(self, item):
        """处理交易明细表格双击事件，显示K线图"""
        try:
            # 检查K线查看开关是否开启
            if not self.kline_view_checkbox.isChecked():
                return
            
            # 获取点击行的数据
            row = item.row()
            first_item = self.trade_details_table.item(row, 0)
            if not first_item:
                return
            
            # 提取存储的数据
            stock_code = first_item.data(Qt.ItemDataRole.UserRole)
            buy_date = first_item.data(Qt.ItemDataRole.UserRole + 1)
            sell_date = first_item.data(Qt.ItemDataRole.UserRole + 2)
            
            if not stock_code:
                QMessageBox.warning(self, "提示", "无法获取股票代码信息")
                return
            
            logger.info(f"准备显示股票 {stock_code} 的K线图")
            
            # 调用stock_viewer显示K线图
            self._show_stock_kline(stock_code, buy_date, sell_date)
            
        except Exception as e:
            logger.error(f"显示K线图时出错: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "错误", f"显示K线图时出错: {str(e)}")
    
    def _show_stock_kline(self, stock_code, buy_date=None, sell_date=None):
        """显示股票K线图"""
        try:
            # 导入stock_viewer
            from utils.stock_viewer import StockViewer
            from PyQt6.QtCore import QDate  # stock_viewer现在使用PyQt6
            
            # 获取数据路径 - 使用与multi_stock_backtest_ui相同的data目录
            current_dir = os.path.dirname(os.path.abspath(__file__))
            data_path = os.path.join(current_dir, "data")
            
            # 创建StockViewer实例
            stock_viewer = StockViewer(data_path)
            
            # 设置股票代码
            stock_viewer.stock_code_entry.setText(stock_code)
            
            # 如果有日期信息，设置日期范围
            if buy_date and sell_date:
                try:
                    import pandas as pd
                    buy_date = pd.to_datetime(buy_date)
                    sell_date = pd.to_datetime(sell_date)
                    
                    # 扩展显示范围，前后各加1个月
                    extended_start = buy_date - pd.Timedelta(days=30)
                    extended_end = sell_date + pd.Timedelta(days=30)
                    
                    # 设置日期范围
                    stock_viewer.start_date.setDate(QDate(extended_start.year, extended_start.month, extended_start.day))
                    stock_viewer.end_date.setDate(QDate(extended_end.year, extended_end.month, extended_end.day))
                    
                    logger.info(f"设置查看日期范围: {extended_start.date()} 到 {extended_end.date()}")
                except Exception as date_error:
                    logger.warning(f"设置日期范围时出错: {date_error}")
            
            # 显示窗口
            stock_viewer.show()
            
            # 尝试自动查询股票数据
            try:
                stock_viewer.query_stock()
                logger.info(f"成功加载股票 {stock_code} 的K线数据")
            except Exception as query_error:
                logger.warning(f"自动查询股票数据时出错: {query_error}")
                # 即使查询失败，也显示窗口让用户手动查询
            
            logger.info(f"成功打开股票 {stock_code} 的K线查看器")
            
        except ImportError:
            QMessageBox.critical(self, "错误", "无法导入股票查看器模块")
        except Exception as e:
            logger.error(f"创建股票查看器时出错: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "错误", f"创建股票查看器时出错: {str(e)}")
    
    def _on_exclude_bse_changed(self, state):
        """处理排除北交所股票复选框状态改变"""
        try:
            exclude_bse = (state == 2)  # Qt.CheckState.Checked = 2
            
            # 更新BacktestSystem的股票列表
            self.backtest_system.update_stock_list(exclude_bse)
            self.available_stocks = self.backtest_system.stock_list
            
            logger.info(f"股票列表已更新，排除北交所: {exclude_bse}，可用股票数: {len(self.available_stocks)}")
            
            # 重新更新stock_info_map
            self._update_stock_info_map()
            
            # 重新填充股票表格
            self._refresh_stock_table()
            
            # 显示状态消息
            if exclude_bse:
                bse_count = sum(1 for stock in self.backtest_system._get_stock_list(exclude_bse=False) 
                               if stock.startswith('8') or stock.startswith('9'))
                self.statusBar().showMessage(f"已排除 {bse_count} 只北交所股票，当前可选股票: {len(self.available_stocks)} 只", 5000)
            else:
                self.statusBar().showMessage(f"已包含所有股票，当前可选股票: {len(self.available_stocks)} 只", 3000)
            
        except Exception as e:
            logger.error(f"处理排除北交所股票选项时出错: {str(e)}", exc_info=True)
            QMessageBox.warning(self, "错误", f"更新股票列表时出错: {str(e)}")
    
    def _update_stock_info_map(self):
        """更新股票信息映射"""
        try:
            # 为可用的股票创建映射
            for code in self.available_stocks:
                if code not in self.stock_info_map:
                    self.stock_info_map[code] = {'name': code, 'industry': '未知'}
                    
            # 尝试从industry_stocks_df获取股票信息
            if hasattr(self, 'industry_stocks_df') and not self.industry_stocks_df.empty:
                for _, row in self.industry_stocks_df.iterrows():
                    code = str(row['代码']).strip()
                    if code in self.available_stocks:
                        self.stock_info_map[code] = {
                            'name': str(row['名称']).strip(),
                            'industry': str(row['行业']).strip()
                        }
        except Exception as e:
            logger.warning(f"更新股票信息映射时出错: {str(e)}")
    
    def _refresh_stock_table(self):
        """重新填充股票表格"""
        try:
            # 保存当前选中状态
            checked_states = {}
            for i in range(self.stock_table.rowCount()):
                checkbox = self.stock_table.cellWidget(i, 0)
                if isinstance(checkbox, QCheckBox):
                    stock_item = self.stock_table.item(i, 1)
                    if stock_item:
                        stock_code = stock_item.text()
                        checked_states[stock_code] = checkbox.isChecked()
            
            # 清空表格并重新设置行数
            self.stock_table.setRowCount(len(self.available_stocks))
            
            # 重新填充表格
            for i, stock_code in enumerate(self.available_stocks):
                # 创建复选框
                checkbox = QCheckBox()
                checkbox.setChecked(checked_states.get(stock_code, False))
                
                # 获取股票名称和行业
                stock_name = self.stock_info_map.get(stock_code, {}).get('name', '')
                stock_industry = self.stock_info_map.get(stock_code, {}).get('industry', '')
                
                # 设置单元格内容
                self.stock_table.setCellWidget(i, 0, checkbox)
                self.stock_table.setItem(i, 1, QTableWidgetItem(str(stock_code)))
                self.stock_table.setItem(i, 2, QTableWidgetItem(str(stock_name)))
                self.stock_table.setItem(i, 3, QTableWidgetItem(str(stock_industry)))
                
        except Exception as e:
            logger.error(f"刷新股票表格时出错: {str(e)}", exc_info=True)

def _run_backtest_with_pullback_signal_strategy(stock_code, data, start_date, end_date,
                                               market_conditions, industry_conditions, buy_conditions, initial_capital, commission_rate, 
                                               slippage, stamp_duty_rate, buy_logic="OR"):
    """
    回踩信号策略版本，使用回踩信号指标作为买入触发条件
    
    策略逻辑：
    1. 回踩信号>1时买入，记录成本价
    2. 每天计算保证盈利价格：第二天价格涨到多少时，卖出一半能让成本降到MA30*0.98
    3. 止损条件：收盘价低于动量止损（在未触发保证盈利前）
    4. 跟踪止盈：触发保证盈利后，收盘价低于MA30*0.98时清仓
    """
    import pandas as pd
    import numpy as np
    
    # 过滤日期范围
    data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    # 检查必要的指标
    required_indicators = [
        'PULLBACK_SIGNAL', 'MA30', 'MOMENTUM_STOP', 'TARGET_PRICE',
        'TREND_STATE', '20DAY_TREND'
    ]
    missing_indicators = [col for col in required_indicators if col not in data.columns]
    
    if missing_indicators:
        print(f"警告: 缺少必要指标 {missing_indicators}，无法执行回踩信号策略")
        return None, None, None
    
    # 加载市场结构数据
    try:
        import os
        market_base_dir = os.path.dirname(os.path.abspath(__file__))
        market_data_dir = os.path.join(market_base_dir, "data")

        market_indicators = MarketIndicators(data_dir=market_data_dir)
        market_data = market_indicators.load_market_structure()
        if market_data is not None and not market_data.empty and 'date' in market_data.columns:
            market_data = market_data.copy()
            market_data['date'] = pd.to_datetime(market_data['date'])
            market_data = market_data.set_index('date', drop=True)

        stock_industry_data = market_indicators.load_industry_stocks()
    except Exception as e:
        print(f"警告: 无法加载市场数据: {e}")
        market_data = None
        stock_industry_data = None
    
    # 获取回踩信号作为买入信号
    buy_signals = data['PULLBACK_SIGNAL'] > 1.0
    
    # 策略状态变量
    has_triggered_profit_guarantee = False  # 是否已触发保证盈利策略
    profit_guarantee_price = 0              # 保证盈利价格
    profit_guarantee_date = None            # 保证盈利触发日期
    max_gain_during_holding = 0.0           # 持仓期间最大浮盈
    
    # 回测变量
    current_position = 0
    current_buy_price = 0
    current_buy_date = None
    cash = initial_capital
    positions = {}
    trades = []
    portfolio_value = []
    
    for date, row in data.iterrows():
        current_price = row['收盘']
        current_ma30 = row['MA30']
        current_momentum_stop = row['MOMENTUM_STOP']
        current_signal = row['PULLBACK_SIGNAL']
        
        # 买入逻辑
        should_buy = False
        if current_position == 0 and buy_signals.loc[date]:
            # 检查市场条件和行业条件
            market_ok = True
            industry_ok = True
            
            if market_data is not None and market_conditions:
                market_ok = _check_market_conditions(market_data, date, market_conditions)
            
            if market_data is not None and stock_industry_data is not None and industry_conditions:
                stock_code_normalized = str(stock_code).zfill(6)
                industry_info = stock_industry_data[stock_industry_data['代码'] == stock_code_normalized]
                stock_industry = None
                if not industry_info.empty:
                    stock_industry = industry_info.iloc[0].get('行业')

                industry_ok = _check_industry_conditions(market_data, date, stock_industry, industry_conditions)
            
            # 检查个股条件
            individual_ok = True
            if buy_conditions:
                individual_ok = _check_individual_conditions(row, buy_conditions, buy_logic)
            
            if market_ok and industry_ok and individual_ok:
                should_buy = True
        
        # 执行买入
        if should_buy:
            # 计算买入数量（使用所有现金）
            shares_to_buy = int(cash / (current_price * (1 + commission_rate + slippage)))
            if shares_to_buy > 0:
                buy_cost = shares_to_buy * current_price * (1 + commission_rate + slippage)
                
                current_position = shares_to_buy
                current_buy_price = current_price * (1 + commission_rate + slippage)
                current_buy_date = date
                cash -= buy_cost
                
                # 计算保证盈利价格
                profit_guarantee_price = (current_ma30 * 0.98 + current_buy_price) / 2
                has_triggered_profit_guarantee = False
                max_gain_during_holding = 0.0
                
                # 记录买入交易
                trades.append({
                    '日期': date.strftime('%Y-%m-%d'),
                    '操作': '买入',
                    '价格': current_price,
                    '数量': shares_to_buy,
                    '成本': current_buy_price,
                    '手续费': buy_cost - shares_to_buy * current_price,
                    '总成本': buy_cost,
                    '策略类型': '回踩信号策略',
                    '回踩信号值': current_signal
                })
        
        # 卖出逻辑
        should_sell = False
        sell_ratio = 0
        sell_reason = ""
        
        if current_position > 0:
            # 计算当前浮盈
            current_gain_pct = (current_price - current_buy_price) / current_buy_price
            max_gain_during_holding = max(max_gain_during_holding, current_gain_pct)
            
            # 1. 检查是否触发保证盈利策略
            if not has_triggered_profit_guarantee and current_high_price >= profit_guarantee_price:
                should_sell = True
                sell_ratio = 50.0  # 卖出一半
                sell_reason = f"触发保证盈利策略，最高价 {current_high_price:.2f} 达到目标 {profit_guarantee_price:.2f}，卖出50%"
                has_triggered_profit_guarantee = True
                profit_guarantee_date = date
                
            # 2. 检查止损条件（仅在未触发保证盈利策略时）
            elif not has_triggered_profit_guarantee and current_price < current_momentum_stop:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"动量止损触发，价格 {current_price:.2f} 低于止损线 {current_momentum_stop:.2f}"
                
            # 3. 检查跟踪止盈条件（仅在已触发保证盈利策略后）
            elif has_triggered_profit_guarantee and current_price < current_ma30 * 0.98:
                should_sell = True
                sell_ratio = 100.0
                sell_reason = f"跟踪止盈触发，价格 {current_price:.2f} 低于MA30*0.98 {current_ma30 * 0.98:.2f}"
        
        # 执行卖出
        if should_sell:
            shares_to_sell = int(current_position * sell_ratio / 100)
            if shares_to_sell > 0:
                sell_income = shares_to_sell * current_price
                commission = sell_income * commission_rate
                stamp_duty = sell_income * stamp_duty_rate
                slippage_cost = sell_income * slippage
                net_sell_income = sell_income - commission - stamp_duty - slippage_cost
                
                cash += net_sell_income
                remaining_position = current_position - shares_to_sell
                
                # 计算这部分交易的收益
                buy_cost_for_this_sell = shares_to_sell * current_buy_price
                trade_profit = net_sell_income - buy_cost_for_this_sell
                trade_return_pct = (trade_profit / buy_cost_for_this_sell) * 100
                
                # 记录卖出交易
                trades.append({
                    '日期': date.strftime('%Y-%m-%d'),
                    '操作': '卖出',
                    '价格': current_price,
                    '数量': shares_to_sell,
                    '收入': net_sell_income,
                    '手续费': commission,
                    '印花税': stamp_duty,
                    '总收入': net_sell_income,
                    '策略类型': '回踩信号策略',
                    '卖出原因': sell_reason,
                    '交易收益': trade_profit,
                    '交易收益率(%)': trade_return_pct,
                    '卖出比例(%)': sell_ratio
                })
                
                if remaining_position == 0:
                    # 完全清仓，重置状态
                    current_buy_price = 0
                    current_buy_date = None
                    has_triggered_profit_guarantee = False
                    profit_guarantee_price = 0
                    profit_guarantee_date = None
                    max_gain_during_holding = 0.0
                else:
                    # 部分卖出后，更新成本价（如果是保证盈利策略触发的卖出）
                    if "保证盈利策略" in sell_reason:
                        # 根据策略设计，剩余持仓的成本应该等于MA30*0.98
                        current_buy_price = current_ma30 * 0.98
                
                current_position = remaining_position
        
        # 更新持仓记录和资产价值
        positions[date] = current_position
        current_value = cash + current_position * current_price
        portfolio_value.append(current_value)
    
    # 处理最终持仓（如果有）
    if current_position > 0:
        final_date = data.index[-1]
        final_price = data.loc[final_date, '收盘']
        final_value = current_position * final_price
        
        # 记录最终清仓
        trades.append({
            '日期': final_date.strftime('%Y-%m-%d'),
            '操作': '最终清仓',
            '价格': final_price,
            '数量': current_position,
            '买入成本': current_position * current_buy_price,
            '卖出收入': final_value,
            '策略类型': '回踩信号策略'
        })
    
    # 计算回测结果
    results_df = pd.DataFrame({
        '日期': data.index,
        '收盘价': data['收盘'],
        '持仓': [positions.get(date, 0) for date in data.index],
        '现金': [cash if date == data.index[-1] else 0 for date in data.index],
        '总资产': portfolio_value
    })
    
    # 计算收益统计
    total_return = (portfolio_value[-1] - initial_capital) / initial_capital * 100
    trade_count = len([t for t in trades if t['操作'] in ['买入', '卖出']])
    
    summary = {
        '策略名称': '回踩信号策略',
        '总收益率(%)': f"{total_return:.2f}",
        '交易次数': trade_count,
        '初始资金': f"{initial_capital:.2f}",
        '最终资产': f"{portfolio_value[-1]:.2f}",
        '策略类型': '回踩信号策略'
    }
    
    # 构建交易日志DataFrame
    trade_log_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    
    return results_df, summary, trade_log_df

def main():
    app = QApplication(sys.argv)
    ui = MultiStockBacktestUI()
    ui.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main() 
