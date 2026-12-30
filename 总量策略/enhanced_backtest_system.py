"""
增强版回测系统 - 集成超高性能预加载
结合了原有回测逻辑和新的超高性能预加载器
"""

import os
import sys
import time
import pandas as pd
import numpy as np
import concurrent.futures
import logging
from typing import Dict, List, Tuple, Optional

# 导入超高性能预加载器
from ultra_fast_preloader import UltraFastPreloader, get_global_preloader
from performance_optimized_backtest import HighPerformanceBacktester

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedBacktestSystem:
    """增强版回测系统 - 集成超高性能预加载"""
    
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        # 初始化超高性能预加载器
        self.preloader = UltraFastPreloader(data_dir)
        # 初始化回测引擎
        self.backtest_engine = HighPerformanceBacktester(data_dir)
        
        logger.info("增强版回测系统初始化完成")
    
    def ultra_fast_batch_backtest(self, stock_codes: List[str], start_date: str, end_date: str,
                                 buy_conditions: List[Dict], buy_logic: str,
                                 sell_conditions: List[Dict], sell_logic: str,
                                 initial_capital: float = 100000, commission_rate: float = 0.0003,
                                 slippage: float = 0.001, stamp_duty_rate: float = 0.001,
                                 max_workers: int = None, preload_indicators: bool = True) -> Dict:
        """超高速批量回测"""
        
        logger.info(f"开始超高速批量回测 {len(stock_codes)} 只股票")
        total_start_time = time.time()
        
        # 第一阶段：超高性能预加载（这是性能提升的关键）
        logger.info("阶段1: 超高性能数据预加载...")
        preload_start = time.time()
        
        # 确定需要预计算的技术指标
        needed_indicators = self._extract_needed_indicators(buy_conditions + sell_conditions)
        
        # 智能预加载数据和指标
        stock_data_cache = self.preloader.smart_preload(
            stock_codes, 
            precompute_indicators=preload_indicators,
            indicators_needed=needed_indicators
        )
        
        preload_time = time.time() - preload_start
        logger.info(f"预加载完成，耗时: {preload_time:.2f}秒，加载成功: {len(stock_data_cache)} 只股票")
        
        if not stock_data_cache:
            logger.error("预加载失败，无法进行回测")
            return {}
        
        # 第二阶段：并行回测计算
        logger.info("阶段2: 并行回测计算...")
        backtest_start = time.time()
        
        # 准备回测任务参数
        task_params = []
        for stock_code in stock_codes:
            if stock_code in stock_data_cache:
                params = {
                    'stock_code': stock_code,
                    'data': stock_data_cache[stock_code],
                    'start_date': start_date,
                    'end_date': end_date,
                    'buy_conditions': buy_conditions,
                    'buy_logic': buy_logic,
                    'sell_conditions': sell_conditions,
                    'sell_logic': sell_logic,
                    'initial_capital': initial_capital,
                    'commission_rate': commission_rate,
                    'slippage': slippage,
                    'stamp_duty_rate': stamp_duty_rate
                }
                task_params.append(params)
        
        # 执行并行回测
        if max_workers is None:
            max_workers = min(8, os.cpu_count())
        
        results = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_stock = {
                executor.submit(enhanced_single_stock_backtest, params): params['stock_code'] 
                for params in task_params
            }
            
            completed = 0
            for future in concurrent.futures.as_completed(future_to_stock):
                stock_code = future_to_stock[future]
                try:
                    result_code, result_data, status = future.result()
                    results[result_code] = {
                        'data': result_data,
                        'status': status
                    }
                    completed += 1
                    
                    if completed % 10 == 0:
                        elapsed = time.time() - backtest_start
                        rate = completed / elapsed
                        eta = (len(task_params) - completed) / rate if rate > 0 else 0
                        logger.info(f"回测进度: {completed}/{len(task_params)} "
                                  f"({rate:.1f}股/秒, 预计剩余: {eta:.1f}秒)")
                        
                except Exception as e:
                    logger.error(f"股票 {stock_code} 回测失败: {e}")
                    results[stock_code] = {
                        'data': None,
                        'status': f'失败: {e}'
                    }
        
        backtest_time = time.time() - backtest_start
        total_time = time.time() - total_start_time
        
        # 统计结果
        success_count = sum(1 for r in results.values() if r['status'] == '成功')
        
        logger.info(f"超高速批量回测完成!")
        logger.info(f"- 预加载耗时: {preload_time:.2f}秒")
        logger.info(f"- 回测计算耗时: {backtest_time:.2f}秒") 
        logger.info(f"- 总耗时: {total_time:.2f}秒")
        logger.info(f"- 成功率: {success_count}/{len(results)}")
        logger.info(f"- 平均速度: {len(stock_codes)/total_time:.1f}股/秒")
        
        return results
    
    def _extract_needed_indicators(self, conditions: List[Dict]) -> List[str]:
        """从交易条件中提取需要的技术指标"""
        indicators = set()
        
        # 默认常用指标
        default_indicators = ['MA5', 'MA10', 'MA20', 'MA30', 'VOL_MA20', '日涨跌幅']
        indicators.update(default_indicators)
        
        # 从条件中提取
        for condition in conditions:
            indicator1 = condition.get('indicator1', '')
            indicator2 = condition.get('indicator2', '')
            
            if indicator1:
                indicators.add(indicator1)
            if indicator2:
                indicators.add(indicator2)
        
        return list(indicators)
    
    def benchmark_preload_performance(self, stock_codes: List[str], 
                                    test_iterations: int = 3) -> Dict:
        """预加载性能基准测试"""
        logger.info(f"开始预加载性能基准测试 - {len(stock_codes)} 只股票, {test_iterations} 次迭代")
        
        results = {
            'original_times': [],
            'enhanced_times': [],
            'speedup_ratios': []
        }
        
        for i in range(test_iterations):
            logger.info(f"第 {i+1}/{test_iterations} 次测试")
            
            # 清理缓存
            self.preloader.clear_cache()
            
            # 测试原始预加载方法
            start_time = time.time()
            original_data = self._original_preload_method(stock_codes)
            original_time = time.time() - start_time
            results['original_times'].append(original_time)
            
            # 清理缓存
            self.preloader.clear_cache()
            
            # 测试增强预加载方法
            start_time = time.time()
            enhanced_data = self.preloader.smart_preload(stock_codes, precompute_indicators=True)
            enhanced_time = time.time() - start_time
            results['enhanced_times'].append(enhanced_time)
            
            # 计算加速比
            speedup = original_time / enhanced_time if enhanced_time > 0 else 0
            results['speedup_ratios'].append(speedup)
            
            logger.info(f"  原始方法: {original_time:.2f}秒")
            logger.info(f"  增强方法: {enhanced_time:.2f}秒")
            logger.info(f"  加速比: {speedup:.1f}x")
        
        # 计算平均值
        avg_original = np.mean(results['original_times'])
        avg_enhanced = np.mean(results['enhanced_times'])
        avg_speedup = np.mean(results['speedup_ratios'])
        
        logger.info(f"基准测试完成:")
        logger.info(f"- 平均原始时间: {avg_original:.2f}秒")
        logger.info(f"- 平均增强时间: {avg_enhanced:.2f}秒") 
        logger.info(f"- 平均加速比: {avg_speedup:.1f}x")
        logger.info(f"- 性能提升: {(avg_speedup-1)*100:.1f}%")
        
        return results
    
    def _original_preload_method(self, stock_codes: List[str]) -> Dict[str, pd.DataFrame]:
        """原始预加载方法（用于对比）"""
        stock_data_cache = {}
        cache_dir = os.path.join(self.data_dir, 'cache')
        
        for stock_code in stock_codes:
            try:
                cache_file = os.path.join(cache_dir, f"{stock_code}_cache.pkl")
                if os.path.exists(cache_file):
                    data = pd.read_pickle(cache_file)
                    if not isinstance(data.index, pd.DatetimeIndex):
                        data.index = pd.to_datetime(data.index)
                    
                    # 计算基本技术指标
                    if len(data) > 30:
                        data['MA5'] = data['收盘'].rolling(5).mean()
                        data['MA10'] = data['收盘'].rolling(10).mean()
                        data['MA20'] = data['收盘'].rolling(20).mean()
                        data['MA30'] = data['收盘'].rolling(30).mean()
                        if '成交量' in data.columns:
                            data['VOL_MA20'] = data['成交量'].rolling(20).mean()
                        data['日涨跌幅'] = data['收盘'].pct_change() * 100
                    
                    stock_data_cache[stock_code] = data
                    
            except Exception as e:
                logger.error(f"原始方法加载股票 {stock_code} 失败: {e}")
        
        return stock_data_cache

def enhanced_single_stock_backtest(params):
    """增强版单股票回测任务"""
    try:
        stock_code = params['stock_code']
        data = params['data']
        start_date = params['start_date']
        end_date = params['end_date']
        buy_conditions = params['buy_conditions']
        buy_logic = params['buy_logic']
        sell_conditions = params['sell_conditions']
        sell_logic = params['sell_logic']
        initial_capital = params['initial_capital']
        commission_rate = params['commission_rate']
        slippage = params['slippage']
        stamp_duty_rate = params['stamp_duty_rate']
        
        # 创建回测引擎实例
        backtest_engine = HighPerformanceBacktester('')
        
        # 执行回测
        result = backtest_engine.optimized_backtest_single_stock(
            stock_code, data, start_date, end_date,
            buy_conditions, buy_logic, sell_conditions, sell_logic,
            initial_capital, commission_rate, slippage, stamp_duty_rate
        )
        
        return result
        
    except Exception as e:
        return params['stock_code'], None, f"失败: {e}"

def performance_comparison_test():
    """性能对比测试"""
    data_dir = r"G:\交易系统V0.5-20250815\总量策略\data"
    
    # 获取测试股票
    cache_dir = os.path.join(data_dir, 'cache')
    test_stocks = []
    
    if os.path.exists(cache_dir):
        for file in os.listdir(cache_dir):
            if file.endswith('_cache.pkl'):
                stock_code = file.replace('_cache.pkl', '')
                test_stocks.append(stock_code)
                if len(test_stocks) >= 30:  # 测试30只股票
                    break
    
    if not test_stocks:
        print("未找到测试数据")
        return
    
    print(f"开始性能对比测试 - {len(test_stocks)} 只股票")
    
    # 创建增强版回测系统
    enhanced_system = EnhancedBacktestSystem(data_dir)
    
    # 设置测试参数
    buy_conditions = [
        {'indicator1': 'MA5', 'condition': '大于', 'indicator2': 'MA20', 'use_value': False}
    ]
    sell_conditions = [
        {'indicator1': '收盘', 'condition': '小于', 'indicator2': 'MA20', 'use_value': False}
    ]
    
    # 测试1: 预加载性能基准测试
    print("\n=== 预加载性能基准测试 ===")
    benchmark_results = enhanced_system.benchmark_preload_performance(test_stocks, test_iterations=2)
    
    # 测试2: 完整回测性能测试
    print("\n=== 完整回测性能测试 ===")
    start_time = time.time()
    
    results = enhanced_system.ultra_fast_batch_backtest(
        test_stocks,
        '2024-01-01',
        '2024-12-31',
        buy_conditions,
        'OR',
        sell_conditions,
        'OR',
        max_workers=4,
        preload_indicators=True
    )
    
    total_time = time.time() - start_time
    success_count = sum(1 for r in results.values() if r['status'] == '成功')
    
    print(f"\n=== 最终性能报告 ===")
    print(f"总测试股票: {len(test_stocks)}")
    print(f"成功回测: {success_count}")
    print(f"总耗时: {total_time:.2f}秒")
    print(f"平均速度: {len(test_stocks)/total_time:.1f}股/秒")
    
    # 显示部分回测结果
    print(f"\n=== 回测结果示例 ===")
    for i, (stock_code, result) in enumerate(results.items()):
        if i >= 5:  # 只显示前5个
            break
        if result['status'] == '成功' and result['data']:
            data = result['data']
            print(f"{stock_code}: 总收益率 {data['total_return']:.2f}%, "
                  f"夏普比率 {data['sharpe_ratio']:.2f}, "
                  f"最大回撤 {data['max_drawdown']:.2f}%, "
                  f"交易次数 {data['num_trades']}")

if __name__ == "__main__":
    performance_comparison_test()