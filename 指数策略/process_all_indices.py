import os
import sys
import pandas as pd
import numpy as np
import glob
import json
import re
from datetime import datetime
import concurrent.futures
import traceback
import multiprocessing
from tqdm import tqdm  # 添加tqdm进度条库
import psutil  # 用于检测系统内存
import gc     # 垃圾回收
import time   # 用于性能统计

# 允许导入上层目录的公共技术指标（用于个股日线指标计算逻辑）
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.append(root_dir)

# 引入通用技术指标（含BASICTREND）
try:
    from 总量策略.utils.technical_indicators import TechnicalIndicators as StockTechnicalIndicators
    HAS_STOCK_TI = True
except Exception:
    HAS_STOCK_TI = False

# 导入技术指标计算器和自定义指标
from technical_indicators import TechnicalIndicatorCalculator
from custom_indicators import register_custom_indicators

# 定义一个独立的处理函数，用于多进程调用
def process_index_data(data_dict):
    """
    处理单个指数数据的独立函数，用于多进程调用
    
    参数:
        data_dict: 包含所有必要处理信息的字典
        
    返回:
        dict: 处理结果信息
    """
    try:
        # 提取参数
        index_code = data_dict['index_code']
        index_name = data_dict['index_name']
        data = data_dict['data']
        output_dir = data_dict['output_dir']
        calculator_indicators = data_dict['calculator_indicators']
        
        # 设置输出路径
        output_file = f"{index_code}-{index_name}_indicators.csv"
        output_path = os.path.join(output_dir, output_file)
        
        # 隐藏处理开始信息
        # print(f"进程 {os.getpid()} 开始处理指数 {index_code}({index_name})")
        
        # 确保数据不为空
        if data is None or data.empty:
            return {
                "index_code": index_code,
                "index_name": index_name,
                "success": False,
                "message": f"数据为空: {index_code}({index_name})"
            }
        
        # 确保日期列是日期类型
        if 'date' in data.columns:
            data['date'] = pd.to_datetime(data['date'])
            
        # 1. 首先计算移动平均线
        def calculate_ma(df, windows):
            result = df.copy()
            for window in windows:
                result[f'MA{window}'] = df['close'].rolling(window=window).mean()
            return result
        
        # 计算MA
        data = calculate_ma(data, [5, 10, 20, 30, 60])
        
        # 2. 创建临时指标计算器计算ADX
        # 这里无法直接使用主进程的计算器，需要重新创建一个
        from technical_indicators import TechnicalIndicatorCalculator
        from custom_indicators import register_custom_indicators, adx
        
        # 如果没有ADX，计算它
        if 'ADX' not in data.columns:
            # 直接使用adx函数，避免需要注册指标
            adx_values = adx(data, n=14, m=1)
            
            if isinstance(adx_values, pd.Series):
                data['ADX'] = adx_values
            elif isinstance(adx_values, pd.DataFrame):
                # 如果返回的是DataFrame，合并结果
                for col in adx_values.columns:
                    data[col] = adx_values[col]
        
        # 3. 手动计算其他指标
        # 由于在多进程中无法使用共享的计算器，我们需要手动计算一些常用指标
        from custom_indicators import (
            sma, ma, stdbias, calculate_trend_signals, calculate_trend,
            calculate_trend_state, calculate_maadx, calculate_maadx_state,
            calculate_liquidity_score, calculate_volume_signals, calculate_position,
            calculate_position_test, calculate_position_optimized, calculate_position_optimized_hold,
            calculate_index_crowding, calculate_pct_change
        )
        
        # 手动定义POSITION分解指标函数
        def get_position_a1(df):
            return pd.Series(50.0, index=df.index)
        
        def get_position_a2(df):
            liquidity_score = calculate_liquidity_score(df)
            return liquidity_score * 10
        
        def get_position_a3(df):
            state = calculate_trend_state(df)
            result = np.where((state == 1) | (state == -1), 1, -1) * 10
            return pd.Series(result, index=df.index)
        
        def get_position_a4(df):
            return pd.Series(20.0, index=df.index)
        
        def get_position_a51(df):
            trend = calculate_trend(df)
            return trend * 5
        
        def get_position_a52(df):
            maadx_state = calculate_maadx_state(df)
            return maadx_state * 10
        
        def get_position_a53(df):
            stdbias_val = stdbias(df)
            return stdbias_val
        
        def get_position_a_total(df):
            a1 = get_position_a1(df)
            a2 = get_position_a2(df)
            a3 = get_position_a3(df)
            a4 = get_position_a4(df)
            a51 = get_position_a51(df)
            a52 = get_position_a52(df)
            a53 = get_position_a53(df)
            return a1 + a2 + a3 + a4 + a51 + a52 + a53
        
        def get_position_aa(df):
            a_total = get_position_a_total(df)
            result = np.where(a_total > 65, a_total + 5, a_total - 5)
            return pd.Series(result, index=df.index)
        
        def get_position_aa1(df):
            aa = get_position_aa(df)
            result = np.minimum(aa, 100)
            return pd.Series(result, index=df.index)
        
        def get_position_aa2(df):
            aa1 = get_position_aa1(df)
            result = np.maximum(aa1, 0)
            return pd.Series(result, index=df.index)
        
        def get_position_aa3(df):
            aa2 = get_position_aa2(df)
            aa2_avg = (aa2 + aa2.shift(1)) / 2
            result = np.where((aa2_avg >= 50) | (aa2_avg <= 20), aa2_avg, 0)
            return pd.Series(result, index=df.index)
        
        def get_position_aa4(df):
            aa2 = get_position_aa2(df)
            aa2_avg = (aa2 + aa2.shift(1)) / 2
            result = np.where((aa2_avg > 20) & (aa2_avg < 50), 20, 0)
            return pd.Series(result, index=df.index)
        
        # 计算其他重要指标
        try:
            # SMA指标
            data['SMA5'] = sma(data, N=5, M=1, price_col='close')
            data['SMA10'] = sma(data, N=10, M=1, price_col='close')
            data['SMA20'] = sma(data, N=20, M=1, price_col='close')
            data['SMA60'] = sma(data, N=60, M=1, price_col='close')
            
            # 其他MA（可能前面已经计算过）
            data['MA200'] = ma(data, N=200, price_col='close')
            
            # 标准化乖离率
            data['STDBIAS'] = stdbias(data)
            
            # 趋势信号
            signals = calculate_trend_signals(data)
            data['BUY1'] = signals['BUY1']
            data['BUY2'] = signals['BUY2'] 
            data['BUY3'] = signals['BUY3']
            data['SELL1'] = signals['SELL1']
            data['SELL2'] = signals['SELL2']
            
            # 趋势判断指标
            data['TREND'] = calculate_trend(data)
            data['STATE'] = calculate_trend_state(data)
            
            # ADX均线距离指标
            data['MAADX'] = calculate_maadx(data)
            data['MAADXSTATE'] = calculate_maadx_state(data)
            
            # 流动性中枢指标
            data['LIQUIDITY_SCORE'] = calculate_liquidity_score(data)
            
            # 成交量信号
            volume_signals = calculate_volume_signals(data)
            if isinstance(volume_signals, pd.DataFrame):
                for col in volume_signals.columns:
                    data[f'VOLUME_SIGNALS_{col}'] = volume_signals[col]
            
            # 仓位信号指标
            data['POSITION'] = calculate_position(data)
            
            # 仓位测试信号指标（新增加的POSITIONTEST指标）
            data['POSITIONTEST'] = calculate_position_test(data)

            # 优化版仓位信号（评分 + 0/1持仓）
            data['POSITION_OPT'] = calculate_position_optimized(data)
            data['POSITION_OPT_HOLD'] = calculate_position_optimized_hold(data)
            
            # POSITION分解指标
            data['POSITION_A1'] = get_position_a1(data)
            data['POSITION_A2'] = get_position_a2(data)
            data['POSITION_A3'] = get_position_a3(data)
            data['POSITION_A4'] = get_position_a4(data)
            data['POSITION_A51'] = get_position_a51(data)
            data['POSITION_A52'] = get_position_a52(data)
            data['POSITION_A53'] = get_position_a53(data)
            data['POSITION_A_TOTAL'] = get_position_a_total(data)
            data['POSITION_AA'] = get_position_aa(data)
            data['POSITION_AA1'] = get_position_aa1(data)
            data['POSITION_AA2'] = get_position_aa2(data)
            data['POSITION_AA3'] = get_position_aa3(data)
            data['POSITION_AA4'] = get_position_aa4(data)

            # 拥挤度指标（需要市场参考数据）
            market_reference_df = data_dict.get('market_reference_data')
            if market_reference_df is not None and not market_reference_df.empty:
                data['CROWDING'] = calculate_index_crowding(data, market_reference_df)

            # 涨跌幅指标
            data['PCT_CHANGE'] = calculate_pct_change(data, price_col='close')

            # 额外：使用通用TechnicalIndicators计算基础趋势等日线指标（与个股保持一致）
            if HAS_STOCK_TI:
                try:
                    ti_input = data.copy()
                    if 'date' in ti_input.columns:
                        ti_input['date'] = pd.to_datetime(ti_input['date'])
                        ti_input.set_index('date', inplace=True)

                    # 重命名基础列以适配StockTechnicalIndicators
                    column_map = {
                        'open': '开盘',
                        'high': '最高',
                        'low': '最低',
                        'close': '收盘',
                        'volume': '成交量',
                        'amount': '成交额'
                    }
                    ti_input.rename(columns=column_map, inplace=True)

                    ti_result = StockTechnicalIndicators.calculate_all(ti_input)
                    ti_result_reset = ti_result.reset_index()

                    # 兼容可能的索引列命名
                    if 'index' in ti_result_reset.columns and 'date' not in ti_result_reset.columns:
                        ti_result_reset.rename(columns={'index': 'date'}, inplace=True)

                    # 只合并新指标，避免覆盖现有列
                    if 'date' in ti_result_reset.columns:
                        new_cols = [c for c in ti_result_reset.columns if c not in data.columns and c != 'date']
                        if new_cols:
                            data = data.merge(ti_result_reset[['date'] + new_cols], on='date', how='left')
                except Exception:
                    # 保持稳健，即使个别指数计算失败也不影响主流程
                    pass

        except Exception as e:
            # 隐藏指标计算错误信息
            # print(f"进程 {os.getpid()} - 计算指标时出错: {str(e)}")
            # 继续处理，不要中断
            pass
        
        # 记录计算结果
        indicators = [col for col in data.columns if col not in ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']]
        
        # 保存结果
        data.to_csv(output_path, index=False, encoding='utf-8-sig')
        
        return {
            "index_code": index_code,
            "index_name": index_name,
            "success": True,
            "skipped": False,
            "indicators_count": len(indicators),
            "message": f"成功处理 {index_code}({index_name}), 计算了 {len(indicators)} 个指标"
        }
        
    except Exception as e:
        error_msg = f"处理指数 {data_dict.get('index_code', 'unknown')}({data_dict.get('index_name', 'unknown')}) 时出错: {str(e)}"
        # 隐藏错误信息输出
        # print(f"进程 {os.getpid()} - 错误: {error_msg}")
        # print(traceback.format_exc())
        return {
            "index_code": data_dict.get('index_code', 'unknown'),
            "index_name": data_dict.get('index_name', 'unknown'),
            "success": False,
            "message": error_msg
        }

class BatchProcessor:
    def __init__(self, data_dir=None, output_dir=None):
        """
        初始化批处理器
        
        参数:
            data_dir: 数据文件夹路径
            output_dir: 输出文件夹路径
        """
        # 获取当前脚本所在目录，然后构建相对路径
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        if data_dir is None:
            data_dir = os.path.join(script_dir, "csi_data")
        if output_dir is None:
            output_dir = os.path.join(script_dir, "processed_data")
            
        self.data_dir = data_dir
        self.output_dir = output_dir
        
        # 确保输出目录存在
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 初始化技术指标计算器
        self.calculator = TechnicalIndicatorCalculator(data_dir=data_dir)
        
        # 注册自定义指标
        register_custom_indicators(self.calculator)
        
        # 手动设置计算器的输出目录
        self.calculator.output_dir = output_dir
        
        # 获取可用指数列表
        self.available_indices = self._get_available_indices()
        # 隐藏找到指数数量的信息
        # print(f"找到 {len(self.available_indices)} 个可用指数")

        # 加载399317国证A指数据作为市场参考数据（用于计算拥挤度）
        self.market_reference_data = self._load_market_reference_data()

        # 用于存储预加载的数据
        self.preloaded_data = {}
    
    def _load_market_reference_data(self):
        """
        加载399317国证A指数据作为市场参考数据（用于计算拥挤度）

        返回:
            DataFrame: 399317国证A指数据，包含date和amount列，如果加载失败返回None
        """
        try:
            # 399317国证A指的文件路径
            reference_file = os.path.join(self.data_dir, "399317-国证A指.csv")

            if not os.path.exists(reference_file):
                print(f"[WARNING] 未找到市场参考数据文件: {reference_file}")
                return None

            # 读取CSV文件
            market_ref_df = pd.read_csv(reference_file, encoding='utf-8-sig')

            # 确保包含必要的列
            if 'date' not in market_ref_df.columns or 'amount' not in market_ref_df.columns:
                print("[WARNING] 市场参考数据缺少必要的列: date 或 amount")
                return None

            # 转换日期列
            market_ref_df['date'] = pd.to_datetime(market_ref_df['date'])

            # 只保留需要的列
            market_ref_df = market_ref_df[['date', 'amount']].copy()

            print(f"[INFO] 成功加载市场参考数据: 399317国证A指，共 {len(market_ref_df)} 条记录")
            return market_ref_df

        except Exception as e:
            print(f"[ERROR] 加载市场参考数据时出错: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _get_available_indices(self):
        """
        获取数据目录下所有可用的指数文件
        """
        indices = []
        
        # 尝试从映射文件中读取指数名称
        mapping_file = os.path.join(self.data_dir, "index_names_mapping.csv")
        name_dict = {}
        
        if os.path.exists(mapping_file):
            try:
                # 直接使用gbk编码读取映射文件，移除日志输出
                mapping_df = pd.read_csv(mapping_file, encoding='gbk')
                name_dict = dict(zip(mapping_df['指数代码'].astype(str), mapping_df['指数名称']))
                
                # 保存映射字典作为类属性
                self.index_name_mapping = name_dict
            except Exception as e:
                # 隐藏映射文件读取失败信息
                # print(f"读取映射文件失败: {e}")
                self.index_name_mapping = {}
        else:
            # 移除不必要的提示
            self.index_name_mapping = {}
        
        # 查找所有CSV文件
        for file in os.listdir(self.data_dir):
            if file.endswith('.csv') and not file.startswith('all_') and file != 'index_names_mapping.csv':
                # 处理新的文件命名格式：代码-名称.csv
                if '-' in file:
                    parts = file.split('-', 1)  # 只在第一个'-'处分割
                    index_code = parts[0]
                    index_name = parts[1].replace('.csv', '')
                else:
                    # 兼容旧格式
                    parts = file.split('_')
                    index_code = parts[0]
                    
                    # 优先使用映射文件中的名称
                    if index_code in name_dict:
                        index_name = name_dict[index_code]
                    elif len(parts) > 1:
                        # 如果文件名中包含名称部分，使用文件名中的名称
                        index_name = '_'.join(parts[1:]).replace('.csv', '')
                    else:
                        # 否则使用代码作为名称
                        index_name = index_code
                
                indices.append((index_code, index_name))
        
        # 按指数名称排序
        indices.sort(key=lambda x: x[1])
        return indices
    
    def process_single_index(self, index_code, index_name):
        """
        处理单个指数数据，计算技术指标

        参数:
            index_code: 指数代码
            index_name: 指数名称

        返回:
            dict: 处理结果信息
        """
        try:
            output_file = f"{index_code}-{index_name}_indicators.csv"
            output_path = os.path.join(self.output_dir, output_file)

            # 检查结果文件是否已存在
            if os.path.exists(output_path):
                return {
                    "index_code": index_code,
                    "index_name": index_name,
                    "success": True,
                    "skipped": True,
                    "message": f"跳过处理: {index_code}({index_name}), 结果文件已存在"
                }

            # 获取数据
            data = self.calculator.load_index_data(index_code=index_code, index_name=index_name)

            if data is None or len(data) == 0:
                # 如果计算器未能加载数据，直接尝试读取CSV文件
                file_found = False
                for possible_file in [
                    f"{index_code}-{index_name}.csv",  # 新格式：代码-名称
                    f"{index_code}.csv",  # 仅代码
                    f"{index_code}_{index_name}.csv",  # 旧格式：代码_名称
                ]:
                    file_path = os.path.join(self.data_dir, possible_file)
                    if os.path.exists(file_path):
                        # 读取CSV文件
                        data = pd.read_csv(file_path)
                        # 移除加载数据的输出
                        file_found = True
                        break

                # 如果仍未找到，尝试其他可能的文件
                if not file_found:
                    for file in os.listdir(self.data_dir):
                        if file.startswith(index_code) and file.endswith('.csv'):
                            file_path = os.path.join(self.data_dir, file)
                            data = pd.read_csv(file_path)
                            # 移除加载数据的输出
                            file_found = True
                            break

                if not file_found or data is None or len(data) == 0:
                    # 隐藏数据文件未找到的信息
                    # print(f"未找到指数 {index_code}({index_name}) 的数据文件或数据为空")
                    return {
                        "index_code": index_code,
                        "index_name": index_name,
                        "success": False,
                        "message": f"未找到数据或数据为空: {index_code}({index_name})"
                    }

                # 确保日期列是日期类型
                if 'date' in data.columns:
                    data['date'] = pd.to_datetime(data['date'])

            # 1. 首先计算移动平均线
            def calculate_ma(df, windows):
                result = df.copy()
                for window in windows:
                    result[f'MA{window}'] = df['close'].rolling(window=window).mean()
                return result

            # 计算MA
            data = calculate_ma(data, [5, 10, 20, 30, 60])

            # 2. 确保优先计算ADX
            if 'ADX' not in data.columns and 'ADX' in self.calculator.indicators:
                # 移除ADX计算输出
                adx_indicator = self.calculator.indicators['ADX']
                adx_values = adx_indicator(data)

                if isinstance(adx_values, pd.Series):
                    data['ADX'] = adx_values
                elif isinstance(adx_values, pd.DataFrame):
                    # 如果返回的是DataFrame，合并结果
                    for col in adx_values.columns:
                        data[col] = adx_values[col]

            # 3. 计算所有其他注册的指标
            # 移除计算提示
            data = self.calculator.calculate_indicators(data)

            # 4. 计算拥挤度指标（process_single_index方法）
            if self.market_reference_data is not None and not self.market_reference_data.empty:
                from custom_indicators import calculate_index_crowding
                data['CROWDING'] = calculate_index_crowding(data, self.market_reference_data)

            # 5. 计算涨跌幅指标（process_single_index方法）
            from custom_indicators import calculate_pct_change
            data['PCT_CHANGE'] = calculate_pct_change(data, price_col='close')

            # 记录计算结果
            indicators = [col for col in data.columns if col not in ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']]

            # 保存结果
            data.to_csv(output_path, index=False, encoding='utf-8-sig')
            
            return {
                "index_code": index_code,
                "index_name": index_name,
                "success": True,
                "skipped": False,
                "indicators_count": len(indicators),
                "records_count": len(data),
                "message": f"成功处理 {index_code}({index_name}), 计算了 {len(indicators)} 个指标, 共 {len(data)} 条记录"
            }
            
        except Exception as e:
            error_msg = f"处理指数 {index_code}({index_name}) 时出错: {str(e)}"
            # 隐藏错误输出
            # print(error_msg)
            # print(traceback.format_exc())
            return {
                "index_code": index_code,
                "index_name": index_name,
                "success": False,
                "message": error_msg
            }
    
    def process_all_indices(self, max_workers=None, use_tqdm=True, skip_existing=True):
        """
        处理所有指数数据
        
        参数:
            max_workers: 最大并行工作线程数，默认为None（使用CPU核心数*2）
            use_tqdm: 是否使用tqdm进度条
            skip_existing: 是否跳过已存在的结果文件
            
        返回:
            dict: 处理结果统计
        """
        # 如果未指定max_workers，则使用CPU核心数*2（考虑到I/O密集型任务）
        if max_workers is None:
            max_workers = max(multiprocessing.cpu_count() * 2, 8)  # 至少使用8个线程
            # 隐藏线程数量信息
            # print(f"将使用 {max_workers} 个线程进行处理")
        
        # 创建结果存储
        results = []
        success_count = 0
        fail_count = 0
        skipped_count = 0
        
        # 显示进度信息
        total_indices = len(self.available_indices)
        
        # 隐藏开始处理信息
        # print(f"开始处理 {total_indices} 个指数...")
        
        # 准备要处理的指数列表
        process_list = []
        if skip_existing:
            for index_code, index_name in self.available_indices:
                output_file = f"{index_code}-{index_name}_indicators.csv"
                output_path = os.path.join(self.output_dir, output_file)
                if not os.path.exists(output_path):
                    process_list.append((index_code, index_name))
                else:
                    # 移除单条跳过的输出
                    skipped_count += 1
                    results.append({
                        "index_code": index_code,
                        "index_name": index_name,
                        "success": True,
                        "skipped": True,
                        "message": f"已存在，跳过处理: {index_code}({index_name})"
                    })
        else:
            process_list = self.available_indices
            
        remaining_count = len(process_list)
        # 只在有需要处理的指数时显示
        if remaining_count > 0:
            print(f"需要处理 {remaining_count} 个指数，跳过 {skipped_count} 个已存在的指数")
        
        # 使用线程池并行处理
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_index = {executor.submit(self.process_single_index, index_code, index_name): (index_code, index_name) 
                               for index_code, index_name in process_list}
            
            # 使用tqdm创建进度条
            if use_tqdm:
                futures_completed = 0
                pbar = tqdm(total=remaining_count, desc="处理进度", unit="指数")
                
                # 收集结果
                for future in concurrent.futures.as_completed(future_to_index):
                    try:
                        result = future.result()
                        results.append(result)
                        
                        if result.get("skipped", False):
                            skipped_count += 1
                        elif result["success"]:
                            success_count += 1
                        else:
                            fail_count += 1
                            
                        # 更新进度条
                        futures_completed += 1
                        pbar.update(1)
                        pbar.set_description(f"处理: {futures_completed}/{remaining_count}, 成功: {success_count}, 失败: {fail_count}")
                        
                    except Exception as exc:
                        index = future_to_index[future]
                        error_msg = f"处理 {index[1]}({index[0]}) 时出错: {str(exc)}"
                        # 隐藏任务错误信息
                        # print(error_msg)
                        results.append({
                            "index_code": index[0],
                            "index_name": index[1],
                            "success": False,
                            "message": error_msg
                        })
                        fail_count += 1
                        
                        # 更新进度条
                        futures_completed += 1
                        pbar.update(1)
                        pbar.set_description(f"处理: {futures_completed}/{remaining_count}, 成功: {success_count}, 失败: {fail_count}")
                
                # 关闭进度条        
                pbar.close()
            else:
                # 不使用tqdm时的处理逻辑 - 减少输出频率
                for i, future in enumerate(concurrent.futures.as_completed(future_to_index)):
                    try:
                        result = future.result()
                        results.append(result)
                        
                        if result.get("skipped", False):
                            skipped_count += 1
                        elif result["success"]:
                            success_count += 1
                        else:
                            fail_count += 1
                            
                        # 只在每完成10%时输出一次进度
                        completed = success_count + fail_count
                        if completed % max(1, int(remaining_count/10)) == 0:
                            percent = (completed / remaining_count) * 100
                            print(f"进度: [{completed}/{remaining_count}] {percent:.1f}% - 成功: {success_count}, 失败: {fail_count}")
                        
                    except Exception as exc:
                        index = future_to_index[future]
                        error_msg = f"处理 {index[1]}({index[0]}) 时出错: {str(exc)}"
                        # 隐藏任务错误信息
                        # print(error_msg)
                        results.append({
                            "index_code": index[0],
                            "index_name": index[1],
                            "success": False,
                            "message": error_msg
                        })
                        fail_count += 1
        
        # 保存处理结果摘要
        summary = {
            "total": total_indices,
            "processed": success_count + fail_count,
            "success": success_count,
            "fail": fail_count,
            "skipped": skipped_count,
            "completion_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "results": results
        }
        
        # 保存摘要到JSON文件
        summary_file = os.path.join(self.output_dir, f"process_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"处理完成，总计: {total_indices}, 处理: {success_count + fail_count}, 成功: {success_count}, 失败: {fail_count}, 跳过: {skipped_count}")
        print(f"摘要已保存到: {summary_file}")
        
        return summary
    
    def preload_all_data(self, skip_existing=True):
        """
        预加载所有需要处理的指数数据到内存
        
        参数:
            skip_existing: 是否跳过已处理的指数
            
        返回:
            tuple: (已加载指数列表, 跳过的指数列表)
        """
        start_time = time.time()
        # 隐藏预加载开始信息
        # print("开始预加载指数数据...")
        
        # 获取系统内存信息
        mem = psutil.virtual_memory()
        total_mem_gb = mem.total / (1024 ** 3)
        available_mem_gb = mem.available / (1024 ** 3)
        
        # 移除内存信息输出
        
        # 确定需要加载的指数列表
        indices_to_load = []
        skipped_indices = []
        
        for index_code, index_name in self.available_indices:
            if skip_existing:
                output_file = f"{index_code}-{index_name}_indicators.csv"
                output_path = os.path.join(self.output_dir, output_file)
                if os.path.exists(output_path):
                    skipped_indices.append((index_code, index_name))
                    continue
            
            indices_to_load.append((index_code, index_name))
        
        # 只在有需要加载的数据时显示
        if len(indices_to_load) > 0:
            print(f"将加载 {len(indices_to_load)} 个指数数据, 跳过 {len(skipped_indices)} 个已处理的指数")
        
        # 使用tqdm创建进度条
        with tqdm(total=len(indices_to_load), desc="预加载数据", unit="指数") as pbar:
            # 逐个加载数据
            for index_code, index_name in indices_to_load:
                try:
                    # 加载数据
                    data = self._load_single_index_data(index_code, index_name)
                    
                    if data is not None and not data.empty:
                        # 保存到预加载数据字典
                        self.preloaded_data[(index_code, index_name)] = data
                        
                        # 统计当前内存占用，但减少输出频率
                        if len(self.preloaded_data) % max(1, int(len(indices_to_load)/10)) == 0:
                            current_mem = psutil.Process().memory_info().rss / (1024 ** 3)
                            pbar.set_description(f"预加载数据 (已加载: {len(self.preloaded_data)}, 内存: {current_mem:.1f}GB)")
                    
                except Exception as e:
                    # 隐藏预加载错误信息
                    # print(f"预加载 {index_code}({index_name}) 数据时出错: {str(e)}")
                    pass
                
                # 更新进度条
                pbar.update(1)
        
        end_time = time.time()
        # 只在成功加载数据时显示结果
        if len(self.preloaded_data) > 0:
            print(f"预加载完成，共加载 {len(self.preloaded_data)} 个指数数据，用时 {end_time - start_time:.1f} 秒")
        
        # 隐藏内存占用信息
        # current_mem_gb = psutil.Process().memory_info().rss / (1024 ** 3)
        # print(f"当前内存占用: {current_mem_gb:.1f}GB")
        
        return indices_to_load, skipped_indices
        
    def _load_single_index_data(self, index_code, index_name):
        """加载单个指数数据"""
        try:
            # 加载数据
            data = self.calculator.load_index_data(index_code=index_code, index_name=index_name)
            
            if data is None or len(data) == 0:
                # 如果计算器未能加载数据，直接尝试读取CSV文件
                file_found = False
                for possible_file in [
                    f"{index_code}-{index_name}.csv",  # 新格式：代码-名称
                    f"{index_code}.csv",  # 仅代码
                    f"{index_code}_{index_name}.csv",  # 旧格式：代码_名称
                ]:
                    file_path = os.path.join(self.data_dir, possible_file)
                    if os.path.exists(file_path):
                        # 读取CSV文件
                        data = pd.read_csv(file_path)
                        # 移除加载数据的输出
                        file_found = True
                        break
                
                # 如果仍未找到，尝试其他可能的文件
                if not file_found:
                    for file in os.listdir(self.data_dir):
                        if file.startswith(index_code) and file.endswith('.csv'):
                            file_path = os.path.join(self.data_dir, file)
                            data = pd.read_csv(file_path)
                            # 移除加载数据的输出
                            file_found = True
                            break
                
                if not file_found or data is None or len(data) == 0:
                    # 隐藏数据加载失败信息
                    # print(f"未找到指数 {index_code}({index_name}) 的数据文件或数据为空")
                    return None
                
                # 确保日期列是日期类型
                if 'date' in data.columns:
                    data['date'] = pd.to_datetime(data['date'])
            
            return data
            
        except Exception as e:
            # 隐藏数据加载错误信息
            # print(f"加载指数 {index_code}({index_name}) 数据时出错: {str(e)}")
            return None
    
    def process_preloaded_index(self, index_code, index_name):
        """
        处理预加载的单个指数数据
        
        参数:
            index_code: 指数代码
            index_name: 指数名称
            
        返回:
            dict: 处理结果信息
        """
        try:
            output_file = f"{index_code}-{index_name}_indicators.csv"
            output_path = os.path.join(self.output_dir, output_file)
            
            # 获取预加载的数据
            data = self.preloaded_data.get((index_code, index_name))
            
            if data is None or data.empty:
                # 隐藏预加载数据为空信息
                # print(f"预加载的指数 {index_code}({index_name}) 数据为空")
                return {
                    "index_code": index_code,
                    "index_name": index_name,
                    "success": False,
                    "message": f"预加载数据为空: {index_code}({index_name})"
                }
            
            # 1. 首先计算移动平均线
            def calculate_ma(df, windows):
                result = df.copy()
                for window in windows:
                    result[f'MA{window}'] = df['close'].rolling(window=window).mean()
                return result
            
            # 计算MA
            data = calculate_ma(data, [5, 10, 20, 30, 60])
            
            # 2. 确保优先计算ADX
            if 'ADX' not in data.columns and 'ADX' in self.calculator.indicators:
                # 移除ADX计算输出
                adx_indicator = self.calculator.indicators['ADX']
                adx_values = adx_indicator(data)
                
                if isinstance(adx_values, pd.Series):
                    data['ADX'] = adx_values
                elif isinstance(adx_values, pd.DataFrame):
                    # 如果返回的是DataFrame，合并结果
                    for col in adx_values.columns:
                        data[col] = adx_values[col]
            
            # 3. 计算所有其他注册的指标
            # 移除计算提示
            data = self.calculator.calculate_indicators(data)

            # 4. 计算拥挤度指标（process_preloaded_index方法）
            if self.market_reference_data is not None and not self.market_reference_data.empty:
                from custom_indicators import calculate_index_crowding
                data['CROWDING'] = calculate_index_crowding(data, self.market_reference_data)

            # 5. 计算涨跌幅指标（process_preloaded_index方法）
            from custom_indicators import calculate_pct_change
            data['PCT_CHANGE'] = calculate_pct_change(data, price_col='close')

            # 记录计算结果
            indicators = [col for col in data.columns if col not in ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']]

            # 保存结果
            data.to_csv(output_path, index=False, encoding='utf-8-sig')

            # 释放内存
            del data
            gc.collect()
            
            return {
                "index_code": index_code,
                "index_name": index_name,
                "success": True,
                "skipped": False,
                "indicators_count": len(indicators),
                "message": f"成功处理 {index_code}({index_name}), 计算了 {len(indicators)} 个技术指标"
            }
            
        except Exception as e:
            error_msg = f"处理指数 {index_code}({index_name}) 时出错: {str(e)}"
            # 隐藏错误输出
            # print(error_msg)
            # print(traceback.format_exc())
            return {
                "index_code": index_code,
                "index_name": index_name,
                "success": False,
                "message": error_msg
            }
    
    def batch_process_preloaded_data(self, max_workers=None, use_multiprocessing=True):
        """
        批量处理预加载的所有指数数据
        
        参数:
            max_workers: 最大并行工作进程/线程数
            use_multiprocessing: 是否使用多进程而非多线程
            
        返回:
            dict: 处理结果统计
        """
        if not self.preloaded_data:
            # 隐藏没有预加载数据的提示
            # print("没有预加载的数据，请先调用preload_all_data()")
            return None
        
        # 如果未指定max_workers，则根据CPU核心数和任务数量确定
        if max_workers is None:
            max_workers = min(multiprocessing.cpu_count(), len(self.preloaded_data))
            
        # 隐藏批量处理开始信息
        # print(f"开始批量处理 {len(self.preloaded_data)} 个预加载指数，使用 {max_workers} 个工作进程")
        
        # 创建结果存储
        results = []
        success_count = 0
        fail_count = 0
        
        # 记录开始时间
        start_time = time.time()
        
        # 准备要处理的指数列表
        indices_to_process = list(self.preloaded_data.keys())
        
        # 准备处理任务参数
        process_tasks = []
        for index_code, index_name in indices_to_process:
            data = self.preloaded_data.get((index_code, index_name))
            if data is not None and not data.empty:
                # 准备数据字典
                task_dict = {
                    'index_code': index_code,
                    'index_name': index_name,
                    'data': data.copy(),  # 复制数据避免共享内存
                    'output_dir': self.output_dir,
                    'calculator_indicators': list(self.calculator.indicators.keys()),
                    'market_reference_data': self.market_reference_data  # 添加市场参考数据
                }
                process_tasks.append(task_dict)
            else:
                # 记录空数据错误
                results.append({
                    "index_code": index_code,
                    "index_name": index_name,
                    "success": False,
                    "message": f"预加载数据为空: {index_code}({index_name})"
                })
                fail_count += 1
                
        # 使用tqdm创建进度条
        with tqdm(total=len(process_tasks), desc="批量处理", unit="指数") as pbar:
            if use_multiprocessing:
                # 使用进程池处理
                with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
                    # 提交所有任务 - 这次传递数据字典参数而不是类方法
                    futures = [executor.submit(process_index_data, task) for task in process_tasks]
                    
                    # 收集结果
                    for future in concurrent.futures.as_completed(futures):
                        try:
                            result = future.result()
                            results.append(result)
                            
                            if result.get("success", False):
                                success_count += 1
                            else:
                                fail_count += 1
                                
                            # 更新进度条
                            pbar.update(1)
                            
                            # 减少内存使用信息的输出频率
                            if (success_count + fail_count) % max(1, int(len(process_tasks)/10)) == 0:
                                mem_usage = psutil.Process().memory_info().rss / (1024 ** 3)
                                pbar.set_description(f"处理进度 (成功: {success_count}, 失败: {fail_count}, 内存: {mem_usage:.1f}GB)")
                                
                        except Exception as exc:
                            error_msg = f"处理任务时出错: {str(exc)}"
                            # 隐藏任务处理错误信息
                            # print(error_msg)
                            results.append({
                                "index_code": "unknown",
                                "index_name": "unknown",
                                "success": False,
                                "message": error_msg
                            })
                            fail_count += 1
                            pbar.update(1)
            else:
                # 使用线程池处理 - 这种情况下可以使用类方法
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # 提交所有任务
                    future_to_index = {
                        executor.submit(self.process_preloaded_index, index_code, index_name): (index_code, index_name)
                        for index_code, index_name in indices_to_process
                    }
                    
                    # 收集结果
                    for future in concurrent.futures.as_completed(future_to_index):
                        try:
                            result = future.result()
                            results.append(result)
                            
                            if result["success"]:
                                success_count += 1
                            else:
                                fail_count += 1
                                
                            # 更新进度条
                            pbar.update(1)
                            
                            # 减少内存使用信息的输出频率
                            if (success_count + fail_count) % max(1, int(len(indices_to_process)/10)) == 0:
                                mem_usage = psutil.Process().memory_info().rss / (1024 ** 3)
                                pbar.set_description(f"处理进度 (成功: {success_count}, 失败: {fail_count}, 内存: {mem_usage:.1f}GB)")
                                
                        except Exception as exc:
                            index = future_to_index[future]
                            error_msg = f"处理 {index[1]}({index[0]}) 时出错: {str(exc)}"
                            # 隐藏任务处理错误信息
                            # print(error_msg)
                            results.append({
                                "index_code": index[0],
                                "index_name": index[1],
                                "success": False,
                                "message": error_msg
                            })
                            fail_count += 1
                            pbar.update(1)
        
        # 记录结束时间
        end_time = time.time()
        process_time = end_time - start_time
        
        # 保存处理结果摘要
        summary = {
            "total_preloaded": len(self.preloaded_data),
            "processed": success_count + fail_count,
            "success": success_count,
            "fail": fail_count,
            "process_time_seconds": process_time,
            "completion_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "results": results
        }
        
        # 保存摘要到JSON文件
        summary_file = os.path.join(self.output_dir, f"preload_process_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"批量处理完成，总计: {len(self.preloaded_data)}, 成功: {success_count}, 失败: {fail_count}")
        print(f"处理总时间: {process_time:.1f}秒，平均每个指数: {process_time/len(self.preloaded_data):.2f}秒")
        print(f"摘要已保存到: {summary_file}")
        
        # 清理预加载数据释放内存
        self.preloaded_data.clear()
        gc.collect()
        
        return summary
    
    def process_with_preload(self, max_workers=None, skip_existing=True, use_multiprocessing=True):
        """
        使用预加载方式处理所有指数数据
        
        参数:
            max_workers: 最大并行工作进程/线程数
            skip_existing: 是否跳过已存在的结果文件
            use_multiprocessing: 是否使用多进程而非多线程
            
        返回:
            dict: 处理结果统计
        """
        # 第1步：预加载所有数据  
        print("开始预加载数据...")
        indices_to_load, skipped_indices = self.preload_all_data(skip_existing=skip_existing)
        
        # 准备结果初始信息
        skipped_results = [{
            "index_code": index_code,
            "index_name": index_name,
            "success": True,
            "skipped": True,
            "message": f"已存在，跳过处理: {index_code}({index_name})"
        } for index_code, index_name in skipped_indices]
        
        # 如果没有需要处理的数据，直接返回
        if not self.preloaded_data:
            # 隐藏没有需要处理数据的信息
            # print("没有需要处理的指数数据")
            summary = {
                "total": len(self.available_indices),
                "processed": 0,
                "success": 0,
                "fail": 0,
                "skipped": len(skipped_indices),
                "completion_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "results": skipped_results
            }
            return summary
        
        # 第2步：批量处理预加载的数据
        # 隐藏处理流程信息
        # print(f"开始处理流程: 2. 并行计算 (共 {len(self.preloaded_data)} 个指数)")
        process_summary = self.batch_process_preloaded_data(
            max_workers=max_workers,
            use_multiprocessing=use_multiprocessing
        )
        
        # 合并结果
        all_results = skipped_results + process_summary["results"]
        
        # 创建完整摘要
        full_summary = {
            "total": len(self.available_indices),
            "processed": process_summary["processed"],
            "success": process_summary["success"],
            "fail": process_summary["fail"],
            "skipped": len(skipped_indices),
            "process_time_seconds": process_summary.get("process_time_seconds", 0),
            "completion_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "results": all_results
        }
        
        # 保存完整摘要到JSON文件
        summary_file = os.path.join(self.output_dir, f"full_process_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(full_summary, f, ensure_ascii=False, indent=2)
        
        print("------------------------------------")
        print(f"全部处理完成，总计: {full_summary['total']} 个指数")
        print(f"处理: {full_summary['processed']} 个，成功: {full_summary['success']} 个，失败: {full_summary['fail']} 个，跳过: {full_summary['skipped']} 个")
        print(f"总处理时间: {full_summary.get('process_time_seconds', 0):.1f} 秒")
        print(f"摘要文件: {summary_file}")
        
        return full_summary

if __name__ == "__main__":
    # 隐藏程序标题信息
    # print("=== 指数技术指标批量处理工具 ===")
    # print("此程序将计算所有指数的技术指标并保存结果")
    
    # 获取当前脚本所在目录，然后构建相对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "csi_data")
    output_dir = os.path.join(script_dir, "processed_data")
    mode_choice = "2"  # 内存预加载模式
    skip_existing = False  # 不跳过已处理的指数，全部重新处理
    max_workers = 16  # 固定使用16个工作进程
    
    # 系统CPU核心数和内存信息
    cpu_count = multiprocessing.cpu_count()
    mem = psutil.virtual_memory()
    total_mem_gb = mem.total / (1024 ** 3)
    available_mem_gb = mem.available / (1024 ** 3)
    
    # 隐藏系统信息和设置信息
    # print(f"\n系统信息: CPU核心数: {cpu_count}, 可用内存: {available_mem_gb:.1f}GB/{total_mem_gb:.1f}GB")
    # print(f"\n使用以下默认设置:")
    # print(f"数据目录: {data_dir}")
    # print(f"输出目录: {output_dir}")
    # print(f"处理模式: {'内存预加载模式' if mode_choice == '2' else '标准模式'}")
    # print(f"是否跳过已处理: {'否' if not skip_existing else '是'}")
    # print(f"工作进程数: {max_workers}")
    
    # 初始化处理器
    processor = BatchProcessor(data_dir=data_dir, output_dir=output_dir)
    
    # 只显示关键信息
    print(f"找到 {len(processor.available_indices)} 个可用指数，开始处理...")
    
    if mode_choice == "1":
        # 标准模式 - 使用多线程逐个处理
        summary = processor.process_all_indices(max_workers=max_workers, use_tqdm=True, skip_existing=skip_existing)
    else:
        # 内存预加载模式 - 使用多进程并行处理
        # 使用预加载方式处理
        summary = processor.process_with_preload(
            max_workers=max_workers, 
            skip_existing=skip_existing,
            use_multiprocessing=True  # 使用多进程
        )
    
    # 显示结果统计 - 仅在未使用预加载模式时显示
    if mode_choice == "1":
        print("\n------------------------------------")
        print(f"处理完成! 总计: {summary['total']} 个指数")
        print(f"处理: {summary.get('processed', 0)} 个")
        print(f"成功: {summary['success']} 个")
        print(f"失败: {summary['fail']} 个")
        print(f"跳过: {summary.get('skipped', 0)} 个")
        
        if summary['fail'] > 0:
            # 显示失败的指数
            print("\n失败的指数:")
            failed_indices = [result for result in summary['results'] if not result.get('success', False) and not result.get('skipped', False)]
            for failed in failed_indices[:5]:  # 只显示前5个失败的
                print(f"  - {failed['index_code']}({failed['index_name']})")
            if len(failed_indices) > 5:
                print(f"  - ...及其他 {len(failed_indices)-5} 个")
        
        print(f"\n结果已保存到目录: {output_dir}") 
