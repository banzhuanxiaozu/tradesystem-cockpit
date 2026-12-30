"""
策略信号更新脚本
批量更新所有个股的策略信号和持有时间指标
"""

import os
import sys
import pandas as pd
import numpy as np
import logging
from datetime import datetime
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
import pickle

# 添加当前目录到路径，以便导入策略信号模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from strategy_signals import add_strategy_signals_to_data, get_default_buy_conditions, add_startup_ma30_strategy_signals_to_data, add_third_high_signals_to_data

# 配置日志 - 优化输出信息
logging.basicConfig(
    level=logging.WARNING,  # 提高日志级别，减少输出
    format='%(levelname)s - %(message)s',  # 简化格式
    handlers=[
        logging.FileHandler('strategy_signals_update.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 添加进度计数器
class ProgressTracker:
    def __init__(self, total=0):
        self.total = total
        self.processed = 0
        self.success = 0
        self.skip = 0
        self.fail = 0
        
    def update(self, result_type):
        self.processed += 1
        if result_type == 'success':
            self.success += 1
        elif result_type == 'skip':
            self.skip += 1
        elif result_type == 'fail':
            self.fail += 1
    
    def show_progress(self, show_every=50):  # 每50个显示一次进度
        if self.processed % show_every == 0 or self.processed == self.total:
            print(f"[INFO] 进度: {self.processed}/{self.total} (成功:{self.success} 跳过:{self.skip} 失败:{self.fail})")

class StrategyConfig:
    """策略配置类，定义每种策略的独立配置"""
    
    @staticmethod
    def get_strategy_config(strategy_type):
        """获取策略配置"""
        if strategy_type == 'startup_ma30':
            return {
                'name': '启动突破+MA30策略',
                'required_indicators': ['启动突破信号', 'MA30', 'BREAKTHROUGH_MOMENTUM_STOP'],
                'signal_column': '启动突破策略信号',
                'holding_column': '启动突破策略持有时间',
                'return_column': '启动突破策略收益率',
                'compute_function': 'add_startup_ma30_strategy_signals_to_data',
                'check_columns': ['启动突破策略信号', '启动突破策略持有时间', '启动突破策略新高次数']
            }
        elif strategy_type == 'third_high':
            return {
                'name': '第三次创新高-前高买入策略',
                'required_indicators': ['首次突破信号', '二次突破信号', 'MA30', 'BREAKTHROUGH_MOMENTUM_STOP'],
                'signal_column': '第三次创新高_买入信号',
                'holding_column': '第三次创新高_持有时间',
                'return_column': '第三次创新高_收益率',
                'compute_function': 'add_third_high_signals_to_data',
                'check_columns': ['第三次创新高_买入信号', '第三次创新高_持有时间', '第三次创新高_仓位状态']
            }
        else:  # default - 暂时禁用33信号策略
            return None


class StrategySignalsUpdater:
    def __init__(self, data_dir="data/processed"):
        """
        初始化策略信号更新器
        
        Args:
            data_dir: 数据目录路径
        """
        # 智能检测数据目录路径
        self.data_dir = self._find_data_dir(data_dir)
        self.success_count = 0
        self.fail_count = 0
        self.skip_count = 0
        self.processed_files = []
        self.failed_files = []
        
        # 确保数据目录存在
        if not os.path.exists(self.data_dir):
            logger.error(f"数据目录不存在: {self.data_dir}")
            raise FileNotFoundError(f"数据目录不存在: {self.data_dir}")

    @staticmethod
    def _load_pickle_with_numpy_compat(file_path):
        """
        兼容 numpy 2.x 生成的 pickle 文件（使用 numpy._core.* 模块路径）。
        如果当前环境缺少 numpy._core 模块，自动重定向到 numpy.core 后再加载。
        """
        try:
            return pd.read_pickle(file_path)
        except ModuleNotFoundError as exc:
            if "numpy._core" not in str(exc):
                raise

            logger.warning("检测到 numpy._core 兼容性问题，尝试回退读取: %s", file_path)

            class _NumpyCompatUnpickler(pickle.Unpickler):
                def find_class(self, module, name):
                    if module.startswith("numpy._core"):
                        module = module.replace("numpy._core", "numpy.core", 1)
                    return super().find_class(module, name)

            with open(file_path, "rb") as f:
                return _NumpyCompatUnpickler(f).load()

    def _check_needs_incremental_update(self, data, stock_code, strategy_type='default'):
        """
        检查指定策略是否需要增量更新最新数据
        
        判断逻辑：
        1. 根据策略类型检查对应的基础指标是否完整
        2. 检查对应策略信号的计算状态
        3. 如果有新的基础数据但对应策略信号没有更新，则需要增量更新
        
        Args:
            data: 股票数据DataFrame
            stock_code: 股票代码
            strategy_type: 策略类型 ('default' 或 'startup_ma30')
            
        Returns:
            bool: 是否需要增量更新该策略
        """
        try:
            # 获取策略配置
            config = StrategyConfig.get_strategy_config(strategy_type)
            if config is None:
                # 策略被禁用，跳过
                return False
            required_indicators = config['required_indicators']
            signal_column = config['signal_column']
            holding_column = config['holding_column']
            
            # 获取最新的基础数据日期
            latest_data_date = data.index.max()
            
            # 检查最近5个交易日的策略信号计算状态
            recent_data = data.tail(5)
            
            for idx, row in recent_data.iterrows():
                # 检查这一天是否有完整的基础指标
                has_complete_indicators = all(
                    col in data.columns and pd.notna(row[col]) 
                    for col in required_indicators
                )
                
                if has_complete_indicators:
                    # 如果有完整的基础指标，检查策略信号是否已计算
                    if signal_column in data.columns and holding_column in data.columns:
                        # 检查这一天的策略信号是否已经计算（不是NaN）
                        signal_calculated = (
                            pd.notna(row.get(signal_column, np.nan)) and 
                            pd.notna(row.get(holding_column, np.nan))
                        )
                        
                        if not signal_calculated:
                            # 减少debug输出
                            return True
                    else:
                        # 没有策略信号列，需要计算
                        return True
            
            # 额外检查：如果最新一天有完整数据但策略信号为NaN
            if not recent_data.empty:
                latest_row = recent_data.iloc[-1]
                has_latest_indicators = all(
                    col in data.columns and pd.notna(latest_row[col]) 
                    for col in required_indicators
                )
                
                if has_latest_indicators:
                    latest_signal_exists = (
                        signal_column in data.columns and 
                        pd.notna(latest_row.get(signal_column, np.nan))
                    )
                    
                    if not latest_signal_exists:
                        # 减少debug输出
                        return True
            
            # 如果所有检查都通过，则不需要更新
            return False
            
        except Exception as e:
            logger.warning(f"检查股票 {stock_code} 是否需要增量更新时出错: {e}")
            # 出错时保守地认为需要更新
            return True

    def _find_data_dir(self, default_data_dir):
        """
        智能查找数据目录路径
        """
        current_dir = os.getcwd()
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 可能的数据目录路径
        possible_paths = [
            # 基于脚本所在目录的相对路径
            os.path.join(script_dir, default_data_dir),                    # 脚本目录/data/processed
            # 基于当前工作目录的相对路径
            default_data_dir,                                              # data/processed
            os.path.join(current_dir, default_data_dir),                   # 当前目录/data/processed
            os.path.join(current_dir, "总量策略", default_data_dir),        # 当前目录/总量策略/data/processed
            os.path.join("总量策略", default_data_dir),                     # 总量策略/data/processed
            os.path.join(".", "总量策略", default_data_dir),                # ./总量策略/data/processed
        ]
        
        # 检查当前工作目录
        if os.path.basename(current_dir) == "总量策略":
            # 已经在总量策略目录下，优先使用相对路径
            possible_paths.insert(0, default_data_dir)
        
        # 查找存在的路径
        for path in possible_paths:
            abs_path = os.path.abspath(path)
            if os.path.exists(abs_path):
                # 减少信息输出
                return abs_path
        
        # 如果都不存在，返回基于脚本目录的默认路径
        default_abs_path = os.path.join(script_dir, default_data_dir)
        print(f"[WARNING] 未找到数据目录，使用默认路径: {default_abs_path}")
        return default_abs_path
    
    def get_stock_files(self):
        """
        获取所有股票数据文件
        """
        files = []
        for filename in os.listdir(self.data_dir):
            if filename.endswith('_daily.pkl'):
                files.append(filename)
        
        # 只在总数较少时显示详细信息
        if len(files) <= 20:
            print(f"[INFO] 找到 {len(files)} 个股票数据文件")
        else:
            print(f"[INFO] 找到 {len(files)} 个股票数据文件，开始批量处理...")
        return sorted(files)
    
    def process_single_stock(self, filename, force_update=False, strategy_type='default'):
        """
        处理单只股票的策略信号更新（优化版）
        
        Args:
            filename: 股票数据文件名
            force_update: 是否强制更新已存在的信号
            strategy_type: 策略类型 ('default' 或 'startup_ma30')
        
        Returns:
            dict: 处理结果
        """
        result = {
            'filename': filename,
            'success': False,
            'message': '',
            'stock_code': '',
            'signal_count': 0,
            'max_holding_days': 0
        }
        
        try:
            # 提取股票代码
            stock_code = filename.replace('_daily.pkl', '')
            result['stock_code'] = stock_code
            
            # 读取数据
            filepath = os.path.join(self.data_dir, filename)
            
            # 优化：检查文件大小
            file_size = os.path.getsize(filepath)
            if file_size < 1024:  # 小于1KB
                result['message'] = f"股票 {stock_code} 文件过小({file_size}字节)，跳过"
                # 减少warning输出
                pass
                return result
            
            data = self._load_pickle_with_numpy_compat(filepath)
            
            # 优化：检查数据行数
            if len(data) < 100:
                result['message'] = f"股票 {stock_code} 数据不足({len(data)}行)，跳过"
                # 减少warning输出
                pass
                return result
            
            # 获取策略配置并检查是否已存在对应的策略信号
            config = StrategyConfig.get_strategy_config(strategy_type)
            if config is None:
                result['message'] = f"策略类型 {strategy_type} 已被禁用，跳过处理"
                # 减少info输出
                pass
                return result
            check_columns = config['check_columns']
            signal_column = config['signal_column']
            holding_column = config['holding_column']
            strategy_name = config['name']
            
            # 检查策略对应的列是否存在
            has_existing_signals = all(col in data.columns for col in check_columns)
            
            if has_existing_signals:
                signal_count = int(data[signal_column].sum())
                max_holding = int(data[holding_column].max())
                has_valid_signals = (signal_count > 0 or max_holding > 0)
            else:
                has_valid_signals = False
            
            if has_existing_signals:
                if not force_update and has_valid_signals:
                    # 非强制更新模式：检查是否需要增量更新最新数据
                    needs_update = self._check_needs_incremental_update(data, stock_code, strategy_type)
                    
                    if not needs_update:
                        # 数据已经是最新的，跳过
                        result['message'] = f"股票 {stock_code} 已存在{strategy_name}信号且数据为最新，跳过"
                        result['signal_count'] = signal_count
                        result['max_holding_days'] = max_holding
                        # 减少跳过信息的输出
                        pass
                        return result
                    else:
                        # 需要增量更新最新数据
                        # 减少增量更新信息
                        pass
                elif force_update:
                    # 强制更新模式：记录将要覆盖的信号
                    # 减少强制更新的详细信息输出
                    pass
            else:
                # 减少首次添加信息
                pass
            
            # 基于策略配置检查必要指标和计算信号
            required_indicators = config['required_indicators']
            missing_indicators = [ind for ind in required_indicators if ind not in data.columns]
            
            if missing_indicators:
                result['message'] = f"股票 {stock_code} 缺少{strategy_name}必要指标: {missing_indicators}"
                # 重要错误才输出
                print(f"[WARNING] {result['message']}")
                return result
            
            # 根据策略配置调用对应的计算函数
            if config['compute_function'] == 'add_startup_ma30_strategy_signals_to_data':
                data_with_signals = add_startup_ma30_strategy_signals_to_data(data)
            elif config['compute_function'] == 'add_third_high_signals_to_data':
                data_with_signals = add_third_high_signals_to_data(data)
            else:  # add_strategy_signals_to_data
                data_with_signals = add_strategy_signals_to_data(
                    data, 
                    buy_conditions=get_default_buy_conditions()
                )
            
            # 统计信号（使用策略配置的列名）
            # 检查列是否存在，如果不存在则跳过处理
            if signal_column not in data_with_signals.columns or holding_column not in data_with_signals.columns:
                result['message'] = f"股票 {stock_code} 策略信号计算失败，缺少必要的列: {signal_column}, {holding_column}"
                # 重要错误才输出
                print(f"[ERROR] {result['message']}")
                return result
            
            # 处理NaN值，将其填充为0
            data_with_signals[signal_column] = data_with_signals[signal_column].fillna(0)
            data_with_signals[holding_column] = data_with_signals[holding_column].fillna(0)
            
            # 处理无限值，将其替换为0
            data_with_signals[signal_column] = data_with_signals[signal_column].replace([np.inf, -np.inf], 0)
            data_with_signals[holding_column] = data_with_signals[holding_column].replace([np.inf, -np.inf], 0)
            
            signal_count = int(data_with_signals[signal_column].sum())
            max_holding_days = int(data_with_signals[holding_column].max())
            
            # 优化：使用更节省内存的数据类型（基于策略配置）
            data_with_signals[signal_column] = data_with_signals[signal_column].astype('int8')
            data_with_signals[holding_column] = data_with_signals[holding_column].astype('int16')
            
            # 如果有收益率列，也进行类型优化
            if config['return_column'] and config['return_column'] in data_with_signals.columns:
                data_with_signals[config['return_column']] = data_with_signals[config['return_column']].astype('float32')
            
            result['signal_count'] = signal_count
            result['max_holding_days'] = max_holding_days
            
            # 保存更新后的数据
            data_with_signals.to_pickle(filepath)
            
            result['success'] = True
            result['message'] = f"股票 {stock_code} 更新成功"
            # 只保存成功信息，不输出到控制台
            pass
            
            # 优化：手动释放内存
            del data, data_with_signals
            
        except Exception as e:
            result['message'] = f"处理 {filename} 时发生错误: {str(e)}"
            # 重要错误才输出
            print(f"[ERROR] {result['message']}")
            # 详细错误信息写入日志文件
            logger.error(traceback.format_exc())
        
        return result
    
    def update_all_stocks(self, max_workers=4, force_update=False, strategy_type='default'):
        """
        批量更新所有股票的策略信号
        
        Args:
            max_workers: 最大并行工作线程数
            force_update: 是否强制更新（覆盖已存在的信号）
            strategy_type: 策略类型 ('default' 或 'startup_ma30')
        """
        print("[INFO] 开始批量更新策略信号...")
        
        # 获取所有股票文件
        stock_files = self.get_stock_files()
        
        if not stock_files:
            logger.warning("没有找到股票数据文件")
            return
        
        if force_update:
            print(f"[INFO] 强制更新模式（策略类型：{strategy_type}）")
        else:
            print(f"[INFO] 增量更新模式（策略类型：{strategy_type}）")
        
        # 创建进度跟踪器
        progress = ProgressTracker(len(stock_files))
        print(f"[INFO] 开始处理 {len(stock_files)} 个股票文件，使用 {max_workers} 个线程")
        
        # 并行处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交任务
            future_to_file = {
                executor.submit(self.process_single_stock, filename, force_update, strategy_type): filename 
                for filename in stock_files
            }
            
            # 处理结果
            for future in as_completed(future_to_file):
                filename = future_to_file[future]
                try:
                    result = future.result()
                    
                    if result['success']:
                        self.success_count += 1
                        self.processed_files.append(result)
                        progress.update('success')
                    else:
                        if '已存在' in result['message'] or '跳过' in result['message']:
                            self.skip_count += 1
                            progress.update('skip')
                        else:
                            self.fail_count += 1
                            self.failed_files.append(result)
                            progress.update('fail')
                    
                    # 显示进度
                    progress.show_progress()
                    
                except Exception as e:
                    self.fail_count += 1
                    error_msg = f"处理 {filename} 时发生异常: {str(e)}"
                    print(f"[ERROR] {error_msg}")
                    progress.update('fail')
                    self.failed_files.append({
                        'filename': filename,
                        'message': error_msg,
                        'success': False
                    })
        
        # 输出统计结果
        self._print_summary()
    
    def _reset_existing_signals(self, stock_files):
        """
        重置已存在的策略信号（用于强制更新）
        改为覆盖模式，不删除列，保持数据结构完整
        """
        # 重置信息不显示
        pass
        
        for filename in stock_files:
            try:
                filepath = os.path.join(self.data_dir, filename)
                data = self._load_pickle_with_numpy_compat(filepath)
                
                # 重置现有的策略信号列为0，而不是删除
                signal_columns = ['策略信号', '策略持有时间']
                for col in signal_columns:
                    if col in data.columns:
                        data[col] = 0  # 重置为0而不是删除列
                
                # 保存
                data.to_pickle(filepath)
                
            except Exception as e:
                print(f"[ERROR] 重置 {filename} 的策略信号时发生错误: {str(e)}")
    
    def _print_summary(self):
        """
        打印更新结果统计
        """
        total_files = self.success_count + self.fail_count + self.skip_count
        
        print("=" * 60)
        print("[INFO] 策略信号更新完成！")
        print("=" * 60)
        print(f"[INFO] 总文件数: {total_files}")
        print(f"[INFO] 成功更新: {self.success_count}")
        print(f"[INFO] 跳过文件: {self.skip_count}")
        print(f"[INFO] 失败文件: {self.fail_count}")
        print("=" * 60)
        
        # 输出成功统计（简化）
        if self.processed_files and self.success_count > 0:
            total_signals = sum(f.get('signal_count', 0) for f in self.processed_files if f.get('signal_count', 0) > 0)
            if total_signals > 0:
                max_holding = max(f.get('max_holding_days', 0) for f in self.processed_files)
                avg_holding = total_signals / len([f for f in self.processed_files if f.get('signal_count', 0) > 0])
                print(f"[INFO] 策略统计: 总持有{total_signals}天, 最大连续{max_holding}天, 平均{avg_holding:.1f}天")
        
        # 输出失败文件（只在有失败时显示）
        if self.failed_files:
            print(f"[WARNING] 失败文件 ({len(self.failed_files)}个):")
            for failed in self.failed_files[:5]:  # 只显示前5个失败
                print(f"  - {failed['filename']}: {failed['message']}")
            if len(self.failed_files) > 5:
                print(f"  ... 及其他 {len(self.failed_files) - 5} 个失败文件")
    
    def update_single_stock_by_code(self, stock_code, force_update=False, strategy_type='default'):
        """
        更新单只股票的策略信号
        
        Args:
            stock_code: 股票代码
            force_update: 是否强制更新
            strategy_type: 策略类型 ('default' 或 'startup_ma30')
        """
        filename = f"{stock_code}_daily.pkl"
        filepath = os.path.join(self.data_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"[ERROR] 股票数据文件不存在: {filepath}")
            return False
        
        # 强制更新模式不需要预先重置，在process_single_stock中直接处理
        
        result = self.process_single_stock(filename, force_update, strategy_type)
        
        if result['success']:
            print(f"[INFO] 单股票更新成功: {result['message']}")
            return True
        else:
            print(f"[ERROR] 单股票更新失败: {result['message']}")
            return False
    
    def verify_signals(self, sample_size=5):
        """
        验证策略信号的正确性
        
        Args:
            sample_size: 验证样本数量
        """
        print("[INFO] 验证策略信号正确性...")
        
        stock_files = self.get_stock_files()
        
        if not stock_files:
            logger.warning("没有找到股票数据文件")
            return
        
        # 随机选择样本
        import random
        sample_files = random.sample(stock_files, min(sample_size, len(stock_files)))
        
        for filename in sample_files:
            try:
                filepath = os.path.join(self.data_dir, filename)
                data = self._load_pickle_with_numpy_compat(filepath)
                
                if '策略信号' not in data.columns:
                    print(f"[WARNING] {filename} 没有策略信号列")
                    continue
                
                # 基本验证
                signals = data['策略信号']
                holding_days = data['策略持有时间']
                
                # 验证信号值
                if not signals.isin([0, 1]).all():
                    print(f"[ERROR] {filename} 策略信号包含非0/1值")
                    continue
                
                # 验证持有时间逻辑
                for i in range(1, len(data)):
                    if signals.iloc[i] == 1:  # 持有
                        if signals.iloc[i-1] == 1:  # 前一天也持有
                            if holding_days.iloc[i] <= holding_days.iloc[i-1]:
                                print(f"[ERROR] {filename} 持有时间递增逻辑错误")
                                break
                        else:  # 前一天不持有
                            if holding_days.iloc[i] != 1:
                                print(f"[ERROR] {filename} 持有时间起始值错误")
                                break
                    else:  # 不持有
                        if holding_days.iloc[i] != 0:
                            print(f"[ERROR] {filename} 不持有时持有时间应为0")
                            break
                
                # 输出验证结果
                stock_code = filename.replace('_daily.pkl', '')
                signal_count = signals.sum()
                max_holding = holding_days.max()
                
                print(f"[INFO] 验证 {stock_code}: 持有日数={signal_count}, 最大连续持有={max_holding}天")
                
            except Exception as e:
                print(f"[ERROR] 验证 {filename} 时发生错误: {str(e)}")
    
    def test_force_update_logic(self, test_stock_code="000001"):
        """
        测试强制更新逻辑是否正确
        """
        print("[INFO] 测试强制更新逻辑...")
        
        filename = f"{test_stock_code}_daily.pkl"
        filepath = os.path.join(self.data_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"[WARNING] 测试股票 {test_stock_code} 不存在，跳过测试")
            return
        
        # 测试1：非强制更新（应该跳过已有信号）
        print("[INFO] 测试1: 非强制更新模式")
        result1 = self.process_single_stock(filename, force_update=False)
        print(f"[INFO] 结果1: {'跳过' if '跳过' in result1['message'] else '处理'}")
        
        # 测试2：强制更新（应该覆盖已有信号）
        print("[INFO] 测试2: 强制更新模式")
        result2 = self.process_single_stock(filename, force_update=True)
        print(f"[INFO] 结果2: {'成功' if result2['success'] else '失败'} - {result2['message']}")
        
        print("[INFO] 强制更新逻辑测试完成")


def show_strategy_menu():
    """
    显示策略选择菜单 - 默认配置：所有策略，8核，强制更新
    """
    print("\n" + "=" * 60)
    print("📊 策略信号更新工具 (默认配置：启动突破+MA30策略，16核，强制更新)")
    print("=" * 60)
    print("快速选项:")
    print()
    print("1. 执行默认配置 (推荐) - 启动突破+MA30策略，16核，强制更新所有股票")
    print("2. 33信号策略 (已禁用)")
    print("3. 启动突破+MA30策略")
    print("4. 验证策略信号")
    print("5. 退出")
    print("-" * 60)
    print("💡 提示：选择1可直接使用最佳配置执行（33信号策略已暂时禁用）")
    
    while True:
        try:
            choice = input("请输入选项 (1-5) [默认: 1]: ").strip()
            if choice == '' or choice == '1':
                return '1'  # 默认选择
            elif choice in ['2', '3', '4', '5']:
                return choice
            else:
                print("❌ 无效选项，请输入 1-5")
        except KeyboardInterrupt:
            print("\n\n👋 用户取消操作")
            return '5'
        except Exception as e:
            print(f"❌ 输入错误: {e}")

def get_update_options():
    """
    获取更新选项
    """
    print("\n" + "-" * 40)
    print("⚙️ 更新选项配置:")
    
    # 强制更新选项
    while True:
        try:
            force_choice = input("是否强制更新? (y/n) [默认: y]: ").strip().lower()
            if force_choice == '' or force_choice == 'y':
                force_update = True
                break
            elif force_choice == 'n':
                force_update = False
                break
            else:
                print("❌ 请输入 y 或 n")
        except KeyboardInterrupt:
            print("\n👋 用户取消操作")
            return None, None, None
    
    # 工作线程数
    while True:
        try:
            workers_input = input("并行工作线程数 [默认: 16]: ").strip()
            if workers_input == '':
                max_workers = 16
                break
            else:
                max_workers = int(workers_input)
                if 1 <= max_workers <= 16:
                    break
                else:
                    print("❌ 线程数应在 1-16 之间")
        except ValueError:
            print("❌ 请输入有效数字")
        except KeyboardInterrupt:
            print("\n👋 用户取消操作")
            return None, None, None
    
    # 单股票选项
    stock_code = None
    while True:
        try:
            stock_choice = input("是否只更新单只股票? (y/n) [默认: n]: ").strip().lower()
            if stock_choice == '' or stock_choice == 'n':
                break
            elif stock_choice == 'y':
                stock_code = input("请输入股票代码 (如: 000001): ").strip()
                if stock_code:
                    break
                else:
                    print("❌ 股票代码不能为空")
            else:
                print("❌ 请输入 y 或 n")
        except KeyboardInterrupt:
            print("\n👋 用户取消操作")
            return None, None, None
    
    return force_update, max_workers, stock_code

def interactive_main():
    """
    交互式主函数 - 简化操作流程
    """
    while True:
        choice = show_strategy_menu()
        
        if choice == '5':
            print("\n👋 感谢使用策略信号更新工具！")
            break
        
        if choice == '1':
            # 默认配置：直接执行所有策略，8核，强制更新
            print(f"\n✅ 使用默认配置: 启动突破+MA30策略，16核，强制更新所有股票")
            
            # 确认执行
            try:
                confirm = input(f"\n是否开始执行? (y/n) [默认: y]: ").strip().lower()
                if confirm != '' and confirm != 'y':
                    print("❌ 已取消执行")
                    continue
            except KeyboardInterrupt:
                print("\n👋 用户取消操作")
                continue
            
            print(f"\n🚀 开始执行策略更新...")
            print("=" * 60)
            
            try:
                # 创建更新器
                updater = StrategySignalsUpdater()
                
                # 处理所有策略，使用默认配置（包含所有可用策略）
                strategy_types = ['startup_ma30', 'third_high']
                default_max_workers = 16
                default_force_update = True
                
                # 简化输出，减少冗余信息
                pass
                
                # 批量更新所有策略
                for strategy_type in strategy_types:
                    config = StrategyConfig.get_strategy_config(strategy_type)
                    print(f"[INFO] 开始批量处理 {config['name']}")
                    updater.update_all_stocks(
                        max_workers=default_max_workers,
                        force_update=default_force_update,
                        strategy_type=strategy_type
                    )
                    print(f"[INFO] 完成 {config['name']} 的批量处理")
                
                print("=" * 60)
                print("🎉 策略更新执行完成！")
                
            except KeyboardInterrupt:
                print("\n⚠️ 用户中断操作")
                print("[INFO] 用户中断操作")
            except Exception as e:
                print(f"❌ 执行过程中发生错误: {str(e)}")
                logger.error(f"执行过程中发生错误: {str(e)}")
                logger.error(traceback.format_exc())
            
            input("\n按回车键返回主菜单...")
            continue
        
        # 其他选项的策略类型映射
        strategy_mapping = {
            '2': ('default', '33信号策略(已禁用)'),
            '3': ('startup_ma30', '启动突破+MA30策略'), 
            '4': ('verify', '验证策略信号')
        }
        
        if choice == '2':
            # 33信号策略已禁用
            print(f"\n❌ 33信号策略已暂时禁用")
            print("   该策略由于计算问题暂时不可用，请选择其他策略。")
            input("\n按回车键返回主菜单...")
            continue
        
        if choice == '4':
            # 验证模式
            print(f"\n🔍 开始验证策略信号...")
            try:
                updater = StrategySignalsUpdater()
                updater.verify_signals(sample_size=5)
                print("✅ 验证完成！")
            except Exception as e:
                print(f"❌ 验证失败: {e}")
                logger.error(f"验证过程中发生错误: {e}")
            
            input("\n按回车键返回主菜单...")
            continue
        
        strategy_type, strategy_name = strategy_mapping[choice]
        
        print(f"\n✅ 已选择: {strategy_name}")
        
        # 获取更新选项
        force_update, max_workers, stock_code = get_update_options()
        if force_update is None:  # 用户取消
            continue
        
        # 显示配置摘要
        print(f"\n📋 配置摘要:")
        print(f"   策略类型: {strategy_name}")
        print(f"   强制更新: {'是' if force_update else '否'}")
        print(f"   工作线程: {max_workers}")
        print(f"   目标股票: {stock_code if stock_code else '所有股票'}")
        
        # 确认执行
        try:
            confirm = input(f"\n是否开始执行? (y/n) [默认: y]: ").strip().lower()
            if confirm != '' and confirm != 'y':
                print("❌ 已取消执行")
                continue
        except KeyboardInterrupt:
            print("\n👋 用户取消操作")
            continue
        
        print(f"\n🚀 开始执行策略更新...")
        print("=" * 60)
        
        try:
            # 创建更新器
            updater = StrategySignalsUpdater()
            
            # 处理策略类型
            strategy_types = [strategy_type]
            # 简化输出，减少冗余信息
            pass
            
            # 执行更新
            if stock_code:
                # 更新单只股票
                for st in strategy_types:
                    config = StrategyConfig.get_strategy_config(st)
                    print(f"[INFO] 处理股票 {stock_code} 的 {config['name']}")
                    success = updater.update_single_stock_by_code(stock_code, force_update=force_update, strategy_type=st)
                    if success:
                        print(f"✅ {config['name']} 更新成功")
                    else:
                        print(f"❌ {config['name']} 更新失败")
            else:
                # 批量更新
                for st in strategy_types:
                    config = StrategyConfig.get_strategy_config(st)
                    print(f"[INFO] 开始批量处理 {config['name']}")
                    updater.update_all_stocks(
                        max_workers=max_workers,
                        force_update=force_update,
                        strategy_type=st
                    )
                    print(f"[INFO] 完成 {config['name']} 的批量处理")
            
            print("=" * 60)
            print("🎉 策略更新执行完成！")
            
        except KeyboardInterrupt:
            print("\n⚠️ 用户中断操作")
            print("[INFO] 用户中断操作")
        except Exception as e:
            print(f"❌ 执行过程中发生错误: {str(e)}")
            print(f"[ERROR] 执行过程中发生错误: {str(e)}")
            logger.error(traceback.format_exc())
        
        input("\n按回车键返回主菜单...")

def main():
    """
    主函数 - 默认使用所有策略，8核，强制更新所有股票
    """
    import argparse
    import sys
    
    # 设置默认配置：所有策略，16核，强制更新，所有股票
    default_strategy_type = 'all'
    default_max_workers = 16
    default_force_update = True
    
    # 检查是否有命令行参数
    if len(sys.argv) > 1:
        # 命令行模式
        parser = argparse.ArgumentParser(description='批量更新策略信号 - 默认：所有策略，16核，强制更新')
        parser.add_argument('--data-dir', default='data/processed', help='数据目录路径')
        parser.add_argument('--max-workers', type=int, default=default_max_workers, help='最大并行工作线程数 [默认: 16]')
        parser.add_argument('--no-force-update', action='store_true', help='关闭强制更新（默认开启强制更新）')
        parser.add_argument('--stock-code', type=str, help='更新指定股票代码（默认处理所有股票）')
        parser.add_argument('--verify', action='store_true', help='验证策略信号正确性')
        parser.add_argument('--test-logic', action='store_true', help='测试强制更新逻辑')
        parser.add_argument('--sample-size', type=int, default=5, help='验证样本大小')
        parser.add_argument('--strategy-type', choices=['default', 'startup_ma30', 'third_high', 'all'], default=default_strategy_type, 
                           help='策略类型: default(33信号策略-已禁用), startup_ma30(启动突破+MA30策略), third_high(第三次创新高-前高买入策略), all(所有可用策略) [默认: all]')
        parser.add_argument('--interactive', action='store_true', help='启动交互式界面')
        
        args = parser.parse_args()
        
        # 强制更新设置（默认开启，除非明确关闭）
        force_update = not args.no_force_update
        
        if args.interactive:
            # 强制进入交互式模式
            interactive_main()
            return
        
        # 创建更新器
        updater = StrategySignalsUpdater(data_dir=args.data_dir)
        
        # 处理策略类型
        if args.strategy_type == 'all':
            strategy_types = ['startup_ma30', 'third_high']  # 包含所有可用策略
            # 简化输出，减少冗余信息
            pass
        else:
            strategy_types = [args.strategy_type]
            strategy_names = {
                'startup_ma30': '启动突破+MA30策略',
                'third_high': '第三次创新高-前高买入策略',
                'default': '33信号策略(已禁用)'
            }
            strategy_name = strategy_names.get(args.strategy_type, "未知策略")
            # 简化输出，减少冗余信息
            pass
        
        # 显示当前配置
        print(f"[INFO] 配置参数: 策略={args.strategy_type}, 线程={args.max_workers}, 强制更新={'[OK]' if force_update else '[NO]'}")
        
        try:
            if args.stock_code:
                # 更新单只股票
                for strategy_type in strategy_types:
                    print(f"[INFO] 处理股票 {args.stock_code} 的 {StrategyConfig.get_strategy_config(strategy_type)['name']}")
                    updater.update_single_stock_by_code(args.stock_code, force_update=force_update, strategy_type=strategy_type)
            elif args.verify:
                # 验证信号
                updater.verify_signals(sample_size=args.sample_size)
            elif args.test_logic:
                # 测试强制更新逻辑
                updater.test_force_update_logic()
            else:
                # 批量更新 - 默认行为
                for strategy_type in strategy_types:
                    # 简化输出，在update_all_stocks中已有进度显示
                    pass
                    updater.update_all_stocks(
                        max_workers=args.max_workers,
                        force_update=force_update,
                        strategy_type=strategy_type
                    )
                    # 简化输出，在统计信息中已显示结果
                    pass
        
        except KeyboardInterrupt:
            print("[INFO] 用户中断操作")
        except Exception as e:
            print(f"[ERROR] 执行过程中发生错误: {str(e)}")
            logger.error(traceback.format_exc())
    else:
        # 没有命令行参数，直接使用默认配置执行
        print("=" * 60)
        print("[INFO] 使用默认配置启动策略信号更新")
        print("=" * 60)
        print(f"[INFO] 默认配置: 所有策略, {default_max_workers}核, 强制更新, 所有股票")
        print("=" * 60)
        
        try:
            # 创建更新器
            updater = StrategySignalsUpdater()
            
            # 处理所有策略（包含所有可用策略）
            strategy_types = ['startup_ma30', 'third_high']
            
            # 批量更新所有股票的所有策略
            for strategy_type in strategy_types:
                config = StrategyConfig.get_strategy_config(strategy_type)
                # 简化输出，在update_all_stocks中已有进度显示
                pass
                updater.update_all_stocks(
                    max_workers=default_max_workers,
                    force_update=default_force_update,
                    strategy_type=strategy_type
                )
                # 简化输出，在统计信息中已显示结果
                pass
            
            print("=" * 60)
            print("[INFO] 所有策略更新完成！")
            print("=" * 60)
            
        except KeyboardInterrupt:
            print("[INFO] 用户中断操作")
        except Exception as e:
            print(f"[ERROR] 执行过程中发生错误: {str(e)}")
            logger.error(traceback.format_exc())


if __name__ == "__main__":
    main() 
