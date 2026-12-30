"""
策略信号指标计算模块
基于保证盈利策略生成持仓信号和持有时间指标
"""

import pandas as pd
import numpy as np
import logging
import os

# 设置日志
logger = logging.getLogger(__name__)

def _generate_signals(data, conditions, logic_operator="OR"):
    """
    根据条件列表生成交易信号
    
    Args:
        data: 股票数据DataFrame
        conditions: 条件列表
        logic_operator: 逻辑操作符，"OR" 或 "AND"
    """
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
        return combined_signal
    
    return pd.Series(0, index=data.index)


def calculate_strategy_signals(data, start_date=None, end_date=None, 
                             buy_conditions=None, commission_rate=0.0003, 
                             slippage=0.001, stamp_duty_rate=0.001, 
                             buy_logic="OR"):
    """
    计算保证盈利策略的持仓信号和持有时间（向量化优化版本）
    
    Args:
        data: 股票数据DataFrame
        start_date: 开始日期
        end_date: 结束日期
        buy_conditions: 买入条件列表
        commission_rate: 手续费率
        slippage: 滑点
        stamp_duty_rate: 印花税率
        buy_logic: 买入逻辑（OR/AND）
    
    Returns:
        tuple: (策略信号Series, 策略持续时间Series)
    """
    
    # 默认买入条件：33信号
    if buy_conditions is None:
        buy_conditions = [
            {
                'indicator1': '33信号',
                'condition': '等于',
                'indicator2': '',
                'use_value': True,
                'value': 1
            }
        ]
    
    # 过滤日期范围
    if start_date is not None and end_date is not None:
        data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        return pd.Series(0, index=data.index), pd.Series(0, index=data.index)
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        logger.warning("数据中没有'收盘'或'收盘价'列")
        return pd.Series(0, index=data.index), pd.Series(0, index=data.index)
    
    # 确保必要指标存在
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP_TEST1']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        logger.warning(f"缺少必要指标 {missing_indicators}，无法执行策略信号计算")
        return pd.Series(0, index=data.index), pd.Series(0, index=data.index)
    
    # 生成买入信号
    buy_signals = _generate_signals(data, buy_conditions, buy_logic)
    
    # 使用向量化算法计算策略信号
    return _calculate_strategy_signals_vectorized(data, buy_signals)


def _calculate_strategy_signals_vectorized(data, buy_signals):
    """
    向量化版本的策略信号计算（大幅提升性能）
    """
    n = len(data)
    
    # 提取关键数据到numpy数组（提升访问速度）
    prices = data['收盘'].values
    ma50 = data['MA50'].values if 'MA50' in data.columns else data['MA30'].values
    momentum_stop = data['BREAKTHROUGH_MOMENTUM_STOP_TEST1'].values
    buy_signals_arr = buy_signals.values
    
    # 初始化结果数组
    strategy_signals = np.zeros(n, dtype=int)
    holding_days = np.zeros(n, dtype=int)
    
    # 策略状态追踪
    position = 0
    buy_price = 0.0
    profit_guarantee_triggered = False
    current_holding_days = 0
    
    # 快速循环处理（相比原来减少了大量Series操作）
    for i in range(1, n):
        price = prices[i]
        ma50_val = ma50[i]
        momentum_stop_val = momentum_stop[i]
        
        # 检查买入信号
        if buy_signals_arr[i] == 1 and position == 0:
            position = 1
            buy_price = price
            profit_guarantee_triggered = False
            current_holding_days = 1
            strategy_signals[i] = 1
            holding_days[i] = current_holding_days
            continue
        
        # 持仓处理
        if position > 0:
            current_holding_days += 1
            
            # 计算保证盈利价格（一次计算，避免重复）
            profit_guarantee_price = max(
                2 * buy_price - ma50_val * 0.98,
                buy_price * 1.01
            ) if ma50_val > 0 else buy_price * 1.01
            
            # 卖出条件判断
            should_sell = False
            
            if not profit_guarantee_triggered:
                if price >= profit_guarantee_price:
                    # 触发保证盈利
                    profit_guarantee_triggered = True
                elif price < momentum_stop_val:
                    # 止损
                    should_sell = True
            else:
                if price < ma50_val * 0.98:
                    # 跟踪止盈
                    should_sell = True
            
            if should_sell:
                # 清仓
                position = 0
                buy_price = 0.0
                profit_guarantee_triggered = False
                current_holding_days = 0
                strategy_signals[i] = 0
                holding_days[i] = 0
            else:
                # 继续持有
                strategy_signals[i] = 1
                holding_days[i] = current_holding_days
        else:
            # 无持仓
            strategy_signals[i] = 0
            holding_days[i] = 0
    
    # 转换回pandas Series
    return (
        pd.Series(strategy_signals, index=data.index),
        pd.Series(holding_days, index=data.index)
    )


def calculate_industry_holding_time_rank(stock_data_dict, industry_data_df, target_date=None):
    """
    计算个股在行业内的持有时间排名
    
    Args:
        stock_data_dict: 所有股票数据字典 {股票代码: DataFrame}
        industry_data_df: 行业分类数据 DataFrame，包含 '代码'、'行业' 列
        target_date: 目标日期，如果为None则计算所有日期
    
    Returns:
        dict: {股票代码: {日期: 排名}} 格式的字典
    """
    # 导入tqdm用于进度条
    from tqdm import tqdm
    
    logger.info("开始计算行业内持有时间排名...")
    
    # 创建股票代码到行业的映射
    stock_industry_map = {}
    for _, row in industry_data_df.iterrows():
        stock_code = str(row['代码']).strip()
        industry = str(row['行业']).strip()
        stock_industry_map[stock_code] = industry
    
    # 获取所有需要计算的日期
    all_dates = set()
    for stock_code, df in stock_data_dict.items():
        if df is not None and not df.empty:
            all_dates.update(df.index)
    
    if target_date:
        all_dates = [pd.to_datetime(target_date)]
    else:
        all_dates = sorted(list(all_dates))
    
    logger.info(f"需要计算 {len(all_dates)} 个交易日的排名")
    
    # 初始化结果字典
    stock_rank_results = {}
    
    # 按日期计算排名，添加进度条
    for date in tqdm(all_dates, desc="计算各日期排名"):
        # 收集当日所有股票的持有时间和成交额数据
        daily_stock_data = []
        
        for stock_code, df in stock_data_dict.items():
            if df is None or df.empty or date not in df.index:
                continue
                
            # 获取行业信息
            industry = stock_industry_map.get(stock_code)
            if not industry:
                continue
            
            # 获取当日数据
            row_data = df.loc[date]
            holding_time = row_data.get('策略持续时间', 0)
            amount = row_data.get('成交额', 0)
            
            # 只处理有持有时间的股票
            if holding_time > 0:
                daily_stock_data.append({
                    'stock_code': stock_code,
                    'industry': industry,
                    'holding_time': holding_time,
                    'amount': amount
                })
        
        # 按行业分组并排序
        industry_groups = {}
        for item in daily_stock_data:
            industry = item['industry']
            if industry not in industry_groups:
                industry_groups[industry] = []
            industry_groups[industry].append(item)
        
        # 在每个行业内排序并分配排名
        for industry, stocks in industry_groups.items():
            # 排序：主要按持有时间降序，次要按成交额降序
            stocks.sort(key=lambda x: (-x['holding_time'], -x['amount']))
            
            # 分配排名
            for rank, stock_info in enumerate(stocks, 1):
                stock_code = stock_info['stock_code']
                
                # 初始化股票结果字典
                if stock_code not in stock_rank_results:
                    stock_rank_results[stock_code] = {}
                
                # 记录排名
                stock_rank_results[stock_code][date] = rank
    
    logger.info(f"行业内持有时间排名计算完成，处理了 {len(all_dates)} 个交易日")
    return stock_rank_results


def add_industry_holding_time_rank_to_data(stock_data_dict, industry_data_df):
    """
    为所有股票数据添加行业内持有时间排名指标
    
    Args:
        stock_data_dict: 所有股票数据字典 {股票代码: DataFrame}
        industry_data_df: 行业分类数据 DataFrame
    
    Returns:
        dict: 更新后的股票数据字典
    """
    # 导入tqdm用于进度条
    from tqdm import tqdm
    
    logger.info("开始为股票数据添加行业内持有时间排名...")
    
    # 计算排名
    rank_results = calculate_industry_holding_time_rank(stock_data_dict, industry_data_df)
    
    # 将排名添加到每只股票的数据中，添加进度条
    logger.info(f"开始为 {len(stock_data_dict)} 只股票添加排名数据...")
    updated_count = 0
    
    for stock_code, df in tqdm(stock_data_dict.items(), desc="添加排名到股票数据"):
        if df is None or df.empty:
            continue
        
        # 初始化排名列，默认为0（表示无排名）
        df['行业持有时间排名'] = 0
        
        # 如果该股票有排名数据，则更新
        if stock_code in rank_results:
            for date, rank in rank_results[stock_code].items():
                if date in df.index:
                    df.loc[date, '行业持有时间排名'] = rank
            updated_count += 1
    
    logger.info(f"成功为 {updated_count} 只股票添加了行业内持有时间排名")
    return stock_data_dict


def calculate_and_save_industry_holding_time_rank():
    """
    计算并保存所有股票的行业内持有时间排名
    这是一个独立的函数，可以用来批量更新所有股票数据
    """
    # 导入tqdm用于进度条
    from tqdm import tqdm
    
    try:
        # 获取当前文件目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(current_dir, "data")
        processed_dir = os.path.join(data_dir, "processed")
        
        # 检查目录是否存在
        if not os.path.exists(processed_dir):
            logger.error(f"处理数据目录不存在: {processed_dir}")
            return False
        
        # 获取行业数据
        logger.info("加载行业分类数据...")
        try:
            from analyze_market_structure import get_industry_data
            industry_data_df = get_industry_data()
            if industry_data_df is None:
                logger.error("无法获取行业分类数据")
                return False
        except ImportError as e:
            logger.error(f"无法导入行业数据函数: {e}")
            return False
        
        # 加载所有股票数据
        logger.info("加载股票数据...")
        stock_data_dict = {}
        stock_files = [f for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
        
        loaded_count = 0
        for file in tqdm(stock_files, desc="加载股票数据"):
            stock_code = file.replace('_daily.pkl', '')
            file_path = os.path.join(processed_dir, file)
            try:
                df = pd.read_pickle(file_path)
                if df is not None and not df.empty:
                    stock_data_dict[stock_code] = df
                    loaded_count += 1
            except Exception as e:
                logger.warning(f"加载股票 {stock_code} 数据失败: {e}")
        
        logger.info(f"成功加载 {loaded_count} 只股票的数据")
        
        # 计算并添加排名
        updated_stock_data = add_industry_holding_time_rank_to_data(stock_data_dict, industry_data_df)
        
        # 保存更新后的数据
        logger.info("保存更新后的股票数据...")
        saved_count = 0
        for stock_code, df in tqdm(updated_stock_data.items(), desc="保存股票数据"):
            file_path = os.path.join(processed_dir, f"{stock_code}_daily.pkl")
            try:
                df.to_pickle(file_path)
                saved_count += 1
            except Exception as e:
                logger.error(f"保存股票 {stock_code} 数据失败: {e}")
        
        logger.info(f"成功保存 {saved_count} 只股票的更新数据")
        return True
        
    except Exception as e:
        logger.error(f"计算行业内持有时间排名时出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def add_strategy_signals_to_data(data, **kwargs):
    """
    为股票数据添加策略信号和持有时间指标
    
    Args:
        data: 股票数据DataFrame
        **kwargs: 传递给calculate_strategy_signals的参数
    
    Returns:
        DataFrame: 包含新增策略信号指标的数据
    """
    
    # 计算策略信号
    strategy_signals, holding_days = calculate_strategy_signals(data, **kwargs)
    
    # 添加到数据中
    data_with_signals = data.copy()
    data_with_signals['策略信号'] = strategy_signals
    data_with_signals['策略持续时间'] = holding_days
    
    return data_with_signals


def add_startup_ma30_strategy_signals_to_data(data, **kwargs):
    """
    为股票数据添加启动突破+MA30策略的信号、持有时间和当前收益率指标
    
    Args:
        data: 股票数据DataFrame
        **kwargs: 传递给calculate_startup_ma30_strategy_signals的参数
    
    Returns:
        DataFrame: 包含新增启动突破+MA30策略指标的数据
    """
    
    # 计算启动突破+MA30策略信号
    buy_signals, holding_days, current_returns, half_signals, sell_signals, position_status, new_high_counts = calculate_startup_ma30_strategy_signals(data, **kwargs)
    
    # 添加到数据中
    data_with_signals = data.copy()
    data_with_signals['启动突破策略信号'] = buy_signals           # 买入信号
    data_with_signals['启动突破策略持有时间'] = holding_days       # 持有时间
    data_with_signals['启动突破策略收益率'] = current_returns     # 当前收益率
    data_with_signals['启动突破策略减半信号'] = half_signals       # 减半信号
    data_with_signals['启动突破策略清仓信号'] = sell_signals       # 清仓信号
    data_with_signals['启动突破策略仓位状态'] = position_status    # 仓位状态
    data_with_signals['启动突破策略新高次数'] = new_high_counts   # 新高次数
    
    return data_with_signals


def get_default_buy_conditions():
    """
    获取默认的买入条件（33信号）
    """
    return [
        {
            'indicator1': '33信号',
            'condition': '等于',
            'indicator2': '',
            'use_value': True,
            'value': 1
        }
    ]


def get_startup_breakthrough_buy_conditions():
    """
    获取启动突破策略的买入条件
    """
    return [
        {
            'indicator1': '启动突破信号',
            'condition': '等于',
            'indicator2': '',
            'use_value': True,
            'value': 1
        }
    ]


def calculate_startup_ma30_strategy_signals(data, start_date=None, end_date=None, 
                                          buy_conditions=None, commission_rate=0.0003, 
                                          slippage=0.001, stamp_duty_rate=0.001, 
                                          buy_logic="OR"):
    """
    计算启动突破+MA30策略的持仓信号、持有时间和当前收益率（向量化优化版本）
    
    策略逻辑：
    1. 启动突破信号买入，记录成本价
    2. 每天计算保证盈利价格：2 * 买入价 - MA30*0.98（不低于买入价*1.01）
    3. 止损条件：收盘价低于动量止损（在未触发保证盈利前）
    4. 跟踪止盈：触发保证盈利后，收盘价低于MA30*0.98时清仓
    
    Args:
        data: 股票数据DataFrame
        start_date: 开始日期
        end_date: 结束日期
        buy_conditions: 买入条件列表（将被忽略，强制使用启动突破信号）
        commission_rate: 手续费率
        slippage: 滑点
        stamp_duty_rate: 印花税率
        buy_logic: 买入逻辑（OR/AND）
    
    Returns:
        tuple: (买入信号Series, 策略持续时间Series, 当前收益率Series, 减半信号Series, 清仓信号Series, 仓位状态Series, 新高次数Series)
    """
    
    # 强制使用启动突破信号作为买入条件
    startup_buy_conditions = get_startup_breakthrough_buy_conditions()
    
    # 过滤日期范围
    if start_date is not None and end_date is not None:
        data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        empty_index = data.index
        return (pd.Series(0, index=empty_index), pd.Series(0, index=empty_index), 
                pd.Series(0.0, index=empty_index), pd.Series(0, index=empty_index), 
                pd.Series(0, index=empty_index), pd.Series(0, index=empty_index), 
                pd.Series(0, index=empty_index))
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        logger.warning("数据中没有'收盘'或'收盘价'列")
        empty_index = data.index
        return (pd.Series(0, index=empty_index), pd.Series(0, index=empty_index), 
                pd.Series(0.0, index=empty_index), pd.Series(0, index=empty_index), 
                pd.Series(0, index=empty_index), pd.Series(0, index=empty_index), 
                pd.Series(0, index=empty_index))
    
    # 确保必要指标存在
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP_TEST1', '启动突破信号']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        logger.warning(f"缺少必要指标 {missing_indicators}，无法执行启动突破+MA30策略信号计算")
        empty_index = data.index
        return (pd.Series(0, index=empty_index), pd.Series(0, index=empty_index), 
                pd.Series(0.0, index=empty_index), pd.Series(0, index=empty_index), 
                pd.Series(0, index=empty_index), pd.Series(0, index=empty_index), 
                pd.Series(0, index=empty_index))
    
    # 生成买入信号
    buy_signals = _generate_signals(data, startup_buy_conditions, buy_logic)
    
    # 使用向量化算法计算策略信号
    return _calculate_startup_ma30_strategy_signals_vectorized(data, buy_signals)


def _calculate_startup_ma30_strategy_signals_vectorized(data, buy_signals):
    """
    向量化版本的启动突破+MA30策略信号计算
    """
    n = len(data)
    
    # 提取关键数据到numpy数组（提升访问速度）
    prices = data['收盘'].values
    high_prices = data['最高'].values if '最高' in data.columns else data['最高价'].values if '最高价' in data.columns else prices
    ma30 = data['MA30'].values
    momentum_stop = data['BREAKTHROUGH_MOMENTUM_STOP_TEST1'].values
    buy_signals_arr = buy_signals.values
    
    # 初始化结果数组
    buy_signals_result = np.zeros(n, dtype=int)     # 买入信号
    holding_days = np.zeros(n, dtype=int)           # 持有时间
    current_returns = np.zeros(n, dtype=float)      # 当前收益率
    half_signals = np.zeros(n, dtype=int)           # 减半信号
    sell_signals = np.zeros(n, dtype=int)           # 清仓信号
    position_status = np.zeros(n, dtype=int)        # 仓位状态
    new_high_counts = np.zeros(n, dtype=int)        # 新高次数
    
    # 策略状态追踪
    position = 0  # 0=空仓, 100=满仓, 50=半仓
    buy_price = 0.0
    profit_guarantee_triggered = False
    current_holding_days = 0
    holding_high_price = 0.0  # 持有期间最高价
    new_high_count = 0       # 当前持有期间新高次数
    
    # 快速循环处理
    for i in range(1, n):
        price = prices[i]
        high_price = high_prices[i]
        ma30_val = ma30[i]
        momentum_stop_val = momentum_stop[i]
        
        # 检查买入信号
        if buy_signals_arr[i] == 1 and position == 0:
            position = 100  # 满仓状态
            buy_price = price
            profit_guarantee_triggered = False
            current_holding_days = 1
            holding_high_price = high_price  # 记录买入当天最高价
            new_high_count = 1  # 买入当天算第一次新高
            buy_signals_result[i] = 1      # 买入信号
            position_status[i] = 100       # 仓位状态：满仓
            holding_days[i] = current_holding_days
            current_returns[i] = 0.0       # 买入当天收益率为0
            new_high_counts[i] = new_high_count  # 新高次数
            continue
        
        # 持仓处理
        if position > 0:
            current_holding_days += 1
            
            # 检查是否创新高
            if high_price > holding_high_price:
                holding_high_price = high_price
                new_high_count += 1
            
            # 计算当前收益率
            current_return_pct = (price / buy_price - 1.0) * 100 if buy_price > 0 else 0.0
            current_returns[i] = current_return_pct
            
            # 计算保证盈利价格：2 * 买入价 - MA30*0.98
            profit_guarantee_price = max(
                2 * buy_price - ma30_val * 0.98,
                buy_price * 1.01
            ) if ma30_val > 0 else buy_price * 1.01
            
            # 卖出条件判断
            should_sell = False
            
            if not profit_guarantee_triggered:
                if high_price >= profit_guarantee_price:
                    # 触发保证盈利，卖出50%（使用最高价判定）
                    profit_guarantee_triggered = True
                    position = 50  # 半仓状态
                    half_signals[i] = 1        # 减半信号
                    position_status[i] = 50    # 仓位状态：半仓
                elif price < momentum_stop_val:
                    # 止损（仍使用收盘价判定）
                    should_sell = True
            else:
                if price < ma30_val * 0.98:
                    # 跟踪止盈
                    should_sell = True
            
            if should_sell:
                # 清仓
                position = 0
                buy_price = 0.0
                profit_guarantee_triggered = False
                current_holding_days = 0
                holding_high_price = 0.0    # 重置持有期间最高价
                new_high_count = 0         # 重置新高次数
                sell_signals[i] = 1         # 清仓信号
                position_status[i] = 0      # 仓位状态：空仓
                holding_days[i] = 0
                current_returns[i] = 0.0
                new_high_counts[i] = 0      # 新高次数重置
            else:
                # 继续持有
                position_status[i] = position  # 保持当前仓位状态
                holding_days[i] = current_holding_days
                new_high_counts[i] = new_high_count  # 记录当前新高次数
        else:
            # 无持仓
            position_status[i] = 0
            holding_days[i] = 0
            current_returns[i] = 0.0
            new_high_counts[i] = 0
    
    # 转换回pandas Series
    return (
        pd.Series(buy_signals_result, index=data.index),    # 买入信号
        pd.Series(holding_days, index=data.index),          # 持有时间
        pd.Series(current_returns, index=data.index),       # 当前收益率
        pd.Series(half_signals, index=data.index),          # 减半信号
        pd.Series(sell_signals, index=data.index),          # 清仓信号
        pd.Series(position_status, index=data.index),       # 仓位状态
        pd.Series(new_high_counts, index=data.index)        # 新高次数
    )


def calculate_third_high_strategy_signals(data, start_date=None, end_date=None, 
                                         commission_rate=0.0003, slippage=0.001, 
                                         stamp_duty_rate=0.001):
    """
    计算第三次创新高-前高买入策略的完整信号（向量化优化版本）
    
    策略逻辑：
    1. 首次突破信号：记录突破高点但不买入
    2. 二次突破信号：记录突破高点但不买入
    3. 第三次创新高：以max(开盘价, 前两次突破最高价)买入
    4. 等待期间跌破动量止损则重置计数
    5. 买入后使用与启动突破策略相同的保证盈利、止损、止盈机制
    
    Args:
        data: 股票数据DataFrame
        start_date: 开始日期
        end_date: 结束日期
        commission_rate: 手续费率
        slippage: 滑点
        stamp_duty_rate: 印花税率
    
    Returns:
        tuple: 包含16个指标的元组
        (突破计数, 首次高点, 二次高点, 前高价格, 历史最高, 等待状态,
         买入信号, 计划价格, 实际价格, 重置信号, 持有时间, 收益率,
         减半信号, 清仓信号, 仓位状态, 新高次数)
    """
    
    # 过滤日期范围
    if start_date is not None and end_date is not None:
        data = data[(data.index >= start_date) & (data.index <= end_date)].copy()
    
    if len(data) == 0:
        empty_index = data.index
        return tuple([pd.Series(0, index=empty_index) for _ in range(16)])
    
    # 确保收盘价列存在
    if '收盘' not in data.columns and '收盘价' in data.columns:
        data['收盘'] = data['收盘价']
    elif '收盘' not in data.columns and '收盘价' not in data.columns:
        logger.warning("数据中没有'收盘'或'收盘价'列")
        empty_index = data.index
        return tuple([pd.Series(0, index=empty_index) for _ in range(16)])
    
    # 确保必要指标存在
    required_indicators = ['MA30', 'BREAKTHROUGH_MOMENTUM_STOP_TEST1', '首次突破信号', '二次突破信号']
    missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
    if missing_indicators:
        logger.warning(f"缺少必要指标 {missing_indicators}，无法执行第三次创新高策略信号计算")
        empty_index = data.index
        return tuple([pd.Series(0, index=empty_index) for _ in range(16)])
    
    # 使用向量化算法计算策略信号
    return _calculate_third_high_signals_vectorized(data)


def _calculate_third_high_signals_vectorized(data):
    """
    向量化版本的第三次创新高策略信号计算
    """
    n = len(data)
    
    # 提取关键数据到numpy数组（提升访问速度）
    prices = data['收盘'].values
    high_prices = data['最高'].values if '最高' in data.columns else data['最高价'].values if '最高价' in data.columns else prices
    open_prices = data['开盘'].values if '开盘' in data.columns else data['开盘价'].values if '开盘价' in data.columns else prices
    ma30 = data['MA30'].values
    momentum_stop = data['BREAKTHROUGH_MOMENTUM_STOP_TEST1'].values
    first_breakthrough_signal = data['首次突破信号'].values
    second_breakthrough_signal = data['二次突破信号'].values
    
    # 初始化结果数组（16个指标）
    breakthrough_counts = np.zeros(n, dtype=int)        # 突破计数器
    first_high_records = np.zeros(n, dtype=float)       # 首次突破高点
    second_high_records = np.zeros(n, dtype=float)      # 二次突破高点
    previous_peak_prices = np.zeros(n, dtype=float)     # 前高价格
    historical_highs = np.zeros(n, dtype=float)         # 历史最高价
    waiting_states = np.zeros(n, dtype=int)             # 等待状态
    buy_signals = np.zeros(n, dtype=int)                # 买入信号
    planned_prices = np.zeros(n, dtype=float)           # 计划价格（前高）
    actual_prices = np.zeros(n, dtype=float)            # 实际价格（买入价）
    reset_signals = np.zeros(n, dtype=int)              # 重置信号
    holding_days = np.zeros(n, dtype=int)               # 持有时间
    current_returns = np.zeros(n, dtype=float)          # 当前收益率
    half_signals = np.zeros(n, dtype=int)               # 减半信号
    sell_signals = np.zeros(n, dtype=int)               # 清仓信号
    position_status = np.zeros(n, dtype=int)            # 仓位状态
    new_high_counts = np.zeros(n, dtype=int)            # 新高次数
    
    # 策略状态追踪
    breakthrough_count = 0
    first_breakthrough_high = 0.0
    second_breakthrough_high = 0.0
    highest_price_record = 0.0
    
    # 持仓状态
    position = 0  # 0=空仓, 100=满仓, 50=半仓
    buy_price = 0.0
    profit_guarantee_triggered = False
    current_holding_days = 0
    holding_high_price = 0.0
    new_high_count = 0
    
    # 快速循环处理
    for i in range(1, n):
        price = prices[i]
        high_price = high_prices[i]
        open_price = open_prices[i]
        ma30_val = ma30[i]
        momentum_stop_val = momentum_stop[i]
        
        # 更新历史最高价记录
        highest_price_record = max(highest_price_record, high_price)
        
        # 记录当前状态到数组
        breakthrough_counts[i] = breakthrough_count
        first_high_records[i] = first_breakthrough_high
        second_high_records[i] = second_breakthrough_high
        previous_peak_prices[i] = max(first_breakthrough_high, second_breakthrough_high) if breakthrough_count >= 2 else 0
        historical_highs[i] = highest_price_record
        waiting_states[i] = 1 if (breakthrough_count in [1, 2] and position == 0) else 0
        
        # 检查突破信号（只在空仓时）
        if position == 0:
            if first_breakthrough_signal[i] == 1 and breakthrough_count == 0:
                breakthrough_count = 1
                first_breakthrough_high = high_price
                # 立即更新当天的显示数组
                breakthrough_counts[i] = 1
                first_high_records[i] = high_price
                waiting_states[i] = 1
            elif second_breakthrough_signal[i] == 1 and breakthrough_count == 1:
                breakthrough_count = 2
                second_breakthrough_high = high_price
                # 立即更新当天的显示数组
                breakthrough_counts[i] = 2
                second_high_records[i] = high_price
                previous_peak_prices[i] = max(first_breakthrough_high, second_breakthrough_high)
                waiting_states[i] = 1
        
        # 检查第三次创新高买入条件
        if breakthrough_count == 2 and position == 0 and high_price > max(first_breakthrough_high, second_breakthrough_high):
            # 计算买入价格
            previous_peak = max(first_breakthrough_high, second_breakthrough_high)
            actual_buy_price = max(open_price, previous_peak)
            
            # 执行买入
            position = 100
            buy_price = actual_buy_price
            profit_guarantee_triggered = False
            current_holding_days = 1
            holding_high_price = high_price
            new_high_count = 1
            
            # 买入后立即重置突破相关状态
            breakthrough_count = 0
            first_breakthrough_high = 0.0
            second_breakthrough_high = 0.0
            
            # 记录买入信号和价格
            buy_signals[i] = 1
            planned_prices[i] = previous_peak
            actual_prices[i] = actual_buy_price
            position_status[i] = 100
            holding_days[i] = current_holding_days
            new_high_counts[i] = new_high_count
            
            # 买入当天立即更新等待状态和突破计数
            breakthrough_counts[i] = breakthrough_count  # 更新为0
            waiting_states[i] = 0  # 买入当天等待状态为0
            continue
        
        # 检查重置条件（空仓且有突破计数时，跌破止损则重置）
        if position == 0 and breakthrough_count > 0 and price < momentum_stop_val:
            breakthrough_count = 0
            first_breakthrough_high = 0.0
            second_breakthrough_high = 0.0
            highest_price_record = max(highest_price_record, high_price)  # 保留历史最高
            reset_signals[i] = 1
            
            # 立即更新当天的状态记录
            waiting_states[i] = 0          # 重置后等待状态清零
            breakthrough_counts[i] = 0      # 更新突破计数为0
            first_high_records[i] = 0.0    # 清空首次高点记录
            second_high_records[i] = 0.0   # 清空二次高点记录
        
        # 持仓处理（与启动突破策略相同）
        if position > 0:
            current_holding_days += 1
            
            # 检查是否创新高
            if high_price > holding_high_price:
                holding_high_price = high_price
                new_high_count += 1
            
            # 计算当前收益率
            current_return_pct = (price / buy_price - 1.0) * 100 if buy_price > 0 else 0.0
            current_returns[i] = current_return_pct
            
            # 计算保证盈利价格
            profit_guarantee_price = max(
                2 * buy_price - ma30_val * 0.98,
                buy_price * 1.01
            ) if ma30_val > 0 else buy_price * 1.01
            
            # 卖出条件判断
            should_sell = False
            
            if not profit_guarantee_triggered:
                if high_price >= profit_guarantee_price:
                    # 触发保证盈利，卖出50%
                    profit_guarantee_triggered = True
                    position = 50
                    half_signals[i] = 1
                    position_status[i] = 50
                elif price < momentum_stop_val:
                    # 止损
                    should_sell = True
            else:
                if price < ma30_val * 0.98:
                    # 跟踪止盈
                    should_sell = True
            
            if should_sell:
                # 清仓
                position = 0
                buy_price = 0.0
                profit_guarantee_triggered = False
                current_holding_days = 0
                holding_high_price = 0.0
                new_high_count = 0
                # 重置突破相关状态，以便开始新的突破计数周期
                breakthrough_count = 0
                first_breakthrough_high = 0.0
                second_breakthrough_high = 0.0
                sell_signals[i] = 1
                position_status[i] = 0
                holding_days[i] = 0
                current_returns[i] = 0.0
                new_high_counts[i] = 0
            else:
                # 继续持有
                position_status[i] = position
                holding_days[i] = current_holding_days
                new_high_counts[i] = new_high_count
        else:
            # 无持仓
            position_status[i] = 0
            holding_days[i] = 0
            current_returns[i] = 0.0
            new_high_counts[i] = 0
    
    # 转换回pandas Series并返回
    return (
        pd.Series(breakthrough_counts, index=data.index),        # 突破计数
        pd.Series(first_high_records, index=data.index),         # 首次高点
        pd.Series(second_high_records, index=data.index),        # 二次高点
        pd.Series(previous_peak_prices, index=data.index),       # 前高价格
        pd.Series(historical_highs, index=data.index),           # 历史最高
        pd.Series(waiting_states, index=data.index),             # 等待状态
        pd.Series(buy_signals, index=data.index),                # 买入信号
        pd.Series(planned_prices, index=data.index),             # 计划价格
        pd.Series(actual_prices, index=data.index),              # 实际价格
        pd.Series(reset_signals, index=data.index),              # 重置信号
        pd.Series(holding_days, index=data.index),               # 持有时间
        pd.Series(current_returns, index=data.index),            # 收益率
        pd.Series(half_signals, index=data.index),               # 减半信号
        pd.Series(sell_signals, index=data.index),               # 清仓信号
        pd.Series(position_status, index=data.index),            # 仓位状态
        pd.Series(new_high_counts, index=data.index)             # 新高次数
    )


def add_third_high_signals_to_data(data, **kwargs):
    """
    为股票数据添加第三次创新高策略的信号和指标
    
    Args:
        data: 股票数据DataFrame
        **kwargs: 传递给calculate_third_high_strategy_signals的参数
    
    Returns:
        DataFrame: 包含新增第三次创新高策略指标的数据
    """
    
    # 计算第三次创新高策略信号
    signals_tuple = calculate_third_high_strategy_signals(data, **kwargs)
    
    # 解包信号
    (breakthrough_counts, first_high_records, second_high_records, 
     previous_peak_prices, historical_highs, waiting_states,
     buy_signals, planned_prices, actual_prices, reset_signals,
     holding_days, current_returns, half_signals, sell_signals,
     position_status, new_high_counts) = signals_tuple
    
    # 添加到数据中
    data_with_signals = data.copy()
    data_with_signals['第三次创新高_突破计数'] = breakthrough_counts
    data_with_signals['第三次创新高_首次高点'] = first_high_records
    data_with_signals['第三次创新高_二次高点'] = second_high_records
    data_with_signals['第三次创新高_前高价格'] = previous_peak_prices
    data_with_signals['第三次创新高_历史最高'] = historical_highs
    data_with_signals['第三次创新高_等待状态'] = waiting_states
    data_with_signals['第三次创新高_买入信号'] = buy_signals
    data_with_signals['第三次创新高_计划价格'] = planned_prices
    data_with_signals['第三次创新高_实际价格'] = actual_prices
    data_with_signals['第三次创新高_重置信号'] = reset_signals
    data_with_signals['第三次创新高_持有时间'] = holding_days
    data_with_signals['第三次创新高_收益率'] = current_returns
    data_with_signals['第三次创新高_减半信号'] = half_signals
    data_with_signals['第三次创新高_清仓信号'] = sell_signals
    data_with_signals['第三次创新高_仓位状态'] = position_status
    data_with_signals['第三次创新高_新高次数'] = new_high_counts
    
    return data_with_signals


def get_third_high_buy_conditions():
    """
    获取第三次创新高策略的形式化买入条件
    注：实际买入逻辑在策略内部处理，不依赖外部条件
    """
    return [
        {
            'indicator1': '第三次创新高_买入信号',
            'condition': '等于',
            'indicator2': '',
            'use_value': True,
            'value': 1
        }
    ]


if __name__ == "__main__":
    # 测试代码
    import os
    
    # 测试单只股票
    current_dir = os.path.dirname(os.path.abspath(__file__))
    test_file = os.path.join(current_dir, "data", "processed", "000001_daily.pkl")
    if os.path.exists(test_file):
        print("测试第三次创新高策略信号计算...")
        data = pd.read_pickle(test_file)
        
        # 测试第三次创新高策略
        try:
            signals_tuple = calculate_third_high_strategy_signals(data)
            if signals_tuple and len(signals_tuple) == 16:
                (breakthrough_counts, first_high_records, second_high_records, 
                 previous_peak_prices, historical_highs, waiting_states,
                 buy_signals, planned_prices, actual_prices, reset_signals,
                 holding_days, current_returns, half_signals, sell_signals,
                 position_status, new_high_counts) = signals_tuple
                
                print(f"\n第三次创新高策略信号统计:")
                print(f"总交易日: {len(buy_signals)}")
                print(f"买入信号次数: {buy_signals.sum()}")
                print(f"最高突破计数: {breakthrough_counts.max()}")
                print(f"等待第三次状态天数: {waiting_states.sum()}")
                print(f"重置信号次数: {reset_signals.sum()}")
                print(f"保证盈利触发次数: {half_signals.sum()}")
                print(f"清仓信号次数: {sell_signals.sum()}")
                print(f"总持有日数: {(position_status > 0).sum()}")
                print(f"最大连续持有天数: {holding_days.max()}")
                
                # 显示买入信号的详细信息
                buy_dates = buy_signals[buy_signals == 1].index
                if len(buy_dates) > 0:
                    print(f"\n买入信号详情（前5个）:")
                    for i, date in enumerate(buy_dates[:5]):
                        planned_price = planned_prices.loc[date]
                        actual_price = actual_prices.loc[date]
                        first_high = first_high_records.loc[date]
                        second_high = second_high_records.loc[date]
                        print(f"  {date.strftime('%Y-%m-%d')}: 首次高点={first_high:.2f}, "
                              f"二次高点={second_high:.2f}, 计划价格={planned_price:.2f}, "
                              f"实际价格={actual_price:.2f}")
                else:
                    print("\n无买入信号产生")
                    
                # 测试数据集成功能
                print("\n测试数据集成功能...")
                data_with_signals = add_third_high_signals_to_data(data)
                added_columns = [col for col in data_with_signals.columns if col.startswith('第三次创新高_')]
                print(f"成功添加 {len(added_columns)} 个新列:")
                for col in added_columns[:5]:  # 显示前5个列名
                    print(f"  {col}")
                if len(added_columns) > 5:
                    print(f"  ... 还有 {len(added_columns)-5} 个列")
                    
            else:
                print(f"第三次创新高策略返回结果异常: {len(signals_tuple) if signals_tuple else 'None'}")
                
        except Exception as e:
            print(f"第三次创新高策略测试失败: {e}")
            import traceback
            traceback.print_exc()
        
        print("\n" + "="*60)
        print("测试原有策略信号计算...")
        data = pd.read_pickle(test_file)
        
        # 使用默认条件计算信号
        signals, holding_days = calculate_strategy_signals(data)
        
        print(f"原有策略信号统计:")
        print(f"总交易日: {len(signals)}")
        print(f"持有日数: {signals.sum()}")
        print(f"持有比例: {signals.sum() / len(signals) * 100:.2f}%")
        print(f"最大连续持有天数: {holding_days.max()}")
        
        # 显示部分结果
        print("\n部分信号结果:")
        result_df = pd.DataFrame({
            '策略信号': signals,
            '策略持续时间': holding_days
        })
        print(result_df[result_df['策略信号'] == 1].head(5))
    else:
        print(f"测试文件不存在: {test_file}")
    
    # 跳过耗时的行业内持有时间排名计算测试
    print("\n[跳过] 行业内持有时间排名计算测试（耗时较长）")
    print("第三次创新高策略实现完成！") 