#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多股票回测性能分析工具
用于识别性能瓶颈：数据IO、指标计算、回测计算
"""

import sys
import os
import time
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from multi_stock_backtest_ui import _run_single_stock_backtest_task

class PerformanceAnalyzer:
    def __init__(self):
        self.results = []
        
    def analyze_performance(self, test_stocks=None, max_stocks=5, strategy_type='startup_ma30_strategy'):
        """
        分析多股票回测性能
        
        参数:
            test_stocks: 指定测试的股票列表，如果为None则自动选择
            max_stocks: 最大测试股票数量
            strategy_type: 策略类型
        """
        print("=" * 80)
        print("[性能分析] 多股票回测性能分析开始")
        print("=" * 80)
        
        # 获取测试股票列表
        if test_stocks is None:
            from simple_backtest_ui import BacktestSystem
            bs = BacktestSystem()
            available_stocks = bs.stock_list[:max_stocks]  # 取前几只股票测试
        else:
            available_stocks = test_stocks[:max_stocks]
            
        print(f"[统计] 测试股票数量: {len(available_stocks)}")
        print(f"[配置] 策略类型: {strategy_type}")
        print(f"[列表] 测试股票: {available_stocks}")
        
        # 准备回测参数
        params_list = []
        for stock_code in available_stocks:
            params = {
                'stock_code': stock_code,
                'start_date_str': '2024-01-01',
                'end_date_str': '2024-12-31',
                'market_conditions': [],
                'industry_conditions': [],
                'buy_conditions': [{'indicator1': '启动突破信号', 'condition': '等于', 'indicator2': '1'}],
                'sell_conditions': [],
                'stop_loss_conditions': [],
                'take_profit_conditions': [],
                'sell_combine_method': 'OR',
                'initial_capital': 100000,
                'commission_rate': 0.0003,
                'slippage': 0.002,
                'stamp_duty_rate': 0.001,
                'data_dir': os.path.join(os.path.dirname(__file__), 'data'),
                'strategy_type': strategy_type,
                'preloaded_data': None  # 不使用预加载，测试完整流程
            }
            params_list.append(params)
        
        # 执行性能测试
        self._run_performance_test(params_list)
        
        # 分析结果
        self._analyze_results()
        
    def _run_performance_test(self, params_list):
        """执行性能测试"""
        print("\n[开始] 执行性能测试...")
        
        # 方式1：串行执行 - 可以看到详细的性能监控信息
        print("\n[串行模式] 详细性能监控:")
        serial_start = time.time()
        
        for i, params in enumerate(params_list):
            print(f"\n--- 处理第 {i+1}/{len(params_list)} 只股票 ---")
            result = _run_single_stock_backtest_task(params)
            self.results.append({
                'stock_code': params['stock_code'],
                'execution_mode': 'serial',
                'result': result
            })
        
        serial_end = time.time()
        serial_time = serial_end - serial_start
        
        print(f"\n[串行结果] 总耗时: {serial_time:.2f}秒")
        print(f"[串行结果] 平均每只股票: {serial_time/len(params_list):.2f}秒")
        
        # 方式2：并行执行 - 测试并行效率（关闭详细监控以减少输出混乱）
        print(f"\n[并行模式] {os.cpu_count()}个进程:")
        parallel_start = time.time()
        
        # 暂时关闭性能监控输出，避免并行时输出混乱
        params_list_parallel = []
        for params in params_list:
            params_parallel = params.copy()
            params_parallel['disable_performance_monitoring'] = True
            params_list_parallel.append(params_parallel)
        
        with ProcessPoolExecutor(max_workers=min(4, len(params_list))) as executor:
            parallel_results = list(executor.map(_run_single_stock_backtest_task, params_list_parallel))
        
        parallel_end = time.time()
        parallel_time = parallel_end - parallel_start
        
        print(f"[并行结果] 总耗时: {parallel_time:.2f}秒")
        print(f"[并行结果] 平均每只股票: {parallel_time/len(params_list):.2f}秒")
        print(f"[性能提升] {serial_time/parallel_time:.1f}x")
        
        # 保存并行结果
        for i, result in enumerate(parallel_results):
            self.results.append({
                'stock_code': params_list[i]['stock_code'],
                'execution_mode': 'parallel',
                'result': result
            })
    
    def _analyze_results(self):
        """分析性能结果"""
        print("\n" + "=" * 80)
        print("[结果分析] 性能分析结果")
        print("=" * 80)
        
        # 统计成功和失败的情况
        serial_results = [r for r in self.results if r['execution_mode'] == 'serial']
        parallel_results = [r for r in self.results if r['execution_mode'] == 'parallel']
        
        print(f"[串行执行] 结果分析:")
        self._analyze_execution_results(serial_results)
        
        print(f"\n[并行执行] 结果分析:")
        self._analyze_execution_results(parallel_results)
        
        # 性能建议
        self._provide_performance_recommendations()
        
    def _analyze_execution_results(self, results):
        """分析执行结果"""
        success_count = 0
        error_count = 0
        
        for r in results:
            stock_code, result = r['result']
            if isinstance(result, str):  # 错误信息
                error_count += 1
                print(f"  [失败] {stock_code}: {result[:100]}...")
            else:  # 成功结果
                success_count += 1
                print(f"  [成功] {stock_code}: 成功")
        
        print(f"  [统计] 成功: {success_count}只, 失败: {error_count}只")
        print(f"  [统计] 成功率: {success_count/(success_count+error_count)*100:.1f}%")
    
    def _provide_performance_recommendations(self):
        """提供性能优化建议"""
        print(f"\n[建议] 性能优化建议:")
        print(f"  1. 数据IO优化:")
        print(f"     - 使用预加载数据可以减少重复的文件读取")
        print(f"     - PKL文件已经包含大部分指标，避免重复计算")
        print(f"  2. 指标计算优化:")
        print(f"     - 大部分指标已预计算，新增指标耗时较少")
        print(f"     - 考虑批量GPU加速计算（如果有大量新指标）")
        print(f"  3. 回测计算优化:")
        print(f"     - 策略逻辑是主要耗时点，可以向量化优化")
        print(f"     - 并行处理可以有效提升整体速度")
        print(f"  4. 内存优化:")
        print(f"     - 及时释放不需要的中间结果")
        print(f"     - 控制并行进程数量避免内存溢出")

def main():
    """主函数 - 运行性能分析"""
    analyzer = PerformanceAnalyzer()
    
    # 选择几只代表性股票进行测试
    test_stocks = ['000001', '000002', '000636', '600000', '600036']
    
    # 运行性能分析
    analyzer.analyze_performance(
        test_stocks=test_stocks,
        max_stocks=3,  # 先测试3只股票
        strategy_type='startup_ma30_strategy'
    )

if __name__ == "__main__":
    main()