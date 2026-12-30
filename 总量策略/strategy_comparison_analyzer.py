#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
策略对比分析器
用于对比分析保证盈利策略优化前后的效果
主要对比指标：胜率、盈利平均值、亏损平均值

作者: AI Assistant
创建日期: 2025年
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from datetime import datetime
import pickle
from pathlib import Path
import logging
from font_config import ensure_chinese_font

# 设置中文字体
ensure_chinese_font()

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class StrategyComparisonAnalyzer:
    """策略对比分析器"""
    
    def __init__(self):
        self.strategy_a_results = {}  # 策略A结果
        self.strategy_b_results = {}  # 策略B结果
        self.comparison_results = {}  # 对比结果
        
    def load_strategy_results(self, results_data, strategy_name):
        """
        加载策略回测结果
        
        Args:
            results_data: 回测结果数据，格式与multi_stock_backtest_ui.py中的multi_results一致
            strategy_name: 策略名称 ('A' 或 'B')
        """
        if strategy_name == 'A':
            self.strategy_a_results = results_data
            # print(f"已加载策略A结果，包含 {len(results_data)} 只股票")  # 注释以提升性能
        elif strategy_name == 'B':
            self.strategy_b_results = results_data
            # print(f"已加载策略B结果，包含 {len(results_data)} 只股票")  # 注释以提升性能
        else:
            raise ValueError("策略名称必须是 'A' 或 'B'")
    
    def load_strategy_from_file(self, file_path, strategy_name, file_format='pickle'):
        """
        从文件加载策略结果
        
        Args:
            file_path: 文件路径
            strategy_name: 策略名称 ('A' 或 'B')
            file_format: 文件格式 ('pickle', 'json')
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        try:
            if file_format == 'pickle':
                with open(file_path, 'rb') as f:
                    results_data = pickle.load(f)
            elif file_format == 'json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    results_data = json.load(f)
            else:
                raise ValueError("不支持的文件格式，仅支持 'pickle' 或 'json'")
            
            self.load_strategy_results(results_data, strategy_name)
            # print(f"成功从文件加载策略{strategy_name}: {file_path}")  # 注释以提升性能
            
        except Exception as e:
            # print(f"加载策略{strategy_name}文件时出错: {str(e)}")  # 注释以提升性能
            raise
    
    def extract_key_metrics(self, results_data):
        """
        提取关键指标统计
        
        Args:
            results_data: 策略结果数据
            
        Returns:
            dict: 包含关键指标统计的字典
        """
        metrics = {
            'win_rates': [],
            'avg_profits': [],
            'avg_losses': [],
            'total_returns': [],
            'total_trades': [],
            'winning_trades': [],
            'max_drawdowns': [],
            'sharpe_ratios': [],
            'stock_codes': []
        }
        
        for stock_code, result in results_data.items():
            if not result or not isinstance(result, dict):
                continue
                
            # 基本指标
            win_rate = result.get('win_rate', 0)
            total_return = result.get('total_return', 0)
            max_drawdown = result.get('max_drawdown', 0)
            sharpe_ratio = result.get('sharpe_ratio', 0)
            total_trades = result.get('total_trades', 0)
            winning_trades = result.get('winning_trades', 0)
            
            # 交易统计
            trade_stats = result.get('trade_stats', {})
            avg_profit = trade_stats.get('avg_profit', 0)
            avg_loss = trade_stats.get('avg_loss', 0)
            
            # 存储指标
            metrics['win_rates'].append(win_rate * 100)  # 转换为百分比
            metrics['avg_profits'].append(avg_profit * 100)  # 转换为百分比
            metrics['avg_losses'].append(avg_loss * 100)  # 转换为百分比
            metrics['total_returns'].append(total_return * 100)  # 转换为百分比
            metrics['total_trades'].append(total_trades)
            metrics['winning_trades'].append(winning_trades)
            metrics['max_drawdowns'].append(max_drawdown * 100)  # 转换为百分比
            metrics['sharpe_ratios'].append(sharpe_ratio)
            metrics['stock_codes'].append(stock_code)
        
        return metrics
    
    def calculate_comparison_stats(self):
        """计算对比统计"""
        if not self.strategy_a_results or not self.strategy_b_results:
            raise ValueError("请先加载两个策略的结果数据")
        
        # 提取指标
        metrics_a = self.extract_key_metrics(self.strategy_a_results)
        metrics_b = self.extract_key_metrics(self.strategy_b_results)
        
        # 找到共同股票
        common_stocks = set(metrics_a['stock_codes']) & set(metrics_b['stock_codes'])
        if not common_stocks:
            raise ValueError("两个策略没有共同的测试股票")
        
        # print(f"找到 {len(common_stocks)} 只共同测试股票") # 注释以提升性能
        
        # 【修复】计算交易级别的总体胜率，与图表保持一致
        # 获取所有交易数据来计算总体胜率
        returns_a = self.extract_trade_returns(self.strategy_a_results, "策略A")
        returns_b = self.extract_trade_returns(self.strategy_b_results, "策略B")
        
        # 计算总体交易统计
        total_trades_a = len(returns_a)
        winning_trades_a = sum(1 for r in returns_a if r > 0)
        total_trades_b = len(returns_b)
        winning_trades_b = sum(1 for r in returns_b if r > 0)
        
        # 交易级别的总体胜率
        overall_win_rate_a = (winning_trades_a / total_trades_a * 100) if total_trades_a > 0 else 0
        overall_win_rate_b = (winning_trades_b / total_trades_b * 100) if total_trades_b > 0 else 0
        
        # 【修复】计算交易级别的平均盈利和平均亏损
        # 提取盈利交易和亏损交易
        profit_trades_a = [r for r in returns_a if r > 0]
        loss_trades_a = [r for r in returns_a if r < 0]
        profit_trades_b = [r for r in returns_b if r > 0]
        loss_trades_b = [r for r in returns_b if r < 0]
        
        # 计算交易级别的平均盈利和平均亏损
        overall_avg_profit_a = np.mean(profit_trades_a) if len(profit_trades_a) > 0 else 0
        overall_avg_loss_a = abs(np.mean(loss_trades_a)) if len(loss_trades_a) > 0 else 0  # 取绝对值
        overall_avg_profit_b = np.mean(profit_trades_b) if len(profit_trades_b) > 0 else 0
        overall_avg_loss_b = abs(np.mean(loss_trades_b)) if len(loss_trades_b) > 0 else 0  # 取绝对值
        
        # 计算共同股票的其他指标（总收益率、最大回撤、夏普比率仍使用平均值）
        a_indices = [i for i, code in enumerate(metrics_a['stock_codes']) if code in common_stocks]
        a_total_returns = [metrics_a['total_returns'][i] for i in a_indices]
        a_max_drawdowns = [metrics_a['max_drawdowns'][i] for i in a_indices]
        a_sharpe_ratios = [metrics_a['sharpe_ratios'][i] for i in a_indices]
        
        b_indices = [i for i, code in enumerate(metrics_b['stock_codes']) if code in common_stocks]
        b_total_returns = [metrics_b['total_returns'][i] for i in b_indices]
        b_max_drawdowns = [metrics_b['max_drawdowns'][i] for i in b_indices]
        b_sharpe_ratios = [metrics_b['sharpe_ratios'][i] for i in b_indices]
        
        # 构建对比结果
        comparison = {
            'common_stocks': list(common_stocks),
            'strategy_a': {
                'name': '策略A（优化前）',
                'win_rate_mean': overall_win_rate_a,  # 【修复】使用总体胜率
                'win_rate_std': 0,  # 总体胜率没有标准差
                'avg_profit_mean': overall_avg_profit_a,  # 【修复】使用交易级别平均盈利
                'avg_profit_std': np.std(profit_trades_a) if len(profit_trades_a) > 0 else 0,  # 盈利交易标准差
                'avg_loss_mean': overall_avg_loss_a,  # 【修复】使用交易级别平均亏损
                'avg_loss_std': np.std([abs(r) for r in loss_trades_a]) if len(loss_trades_a) > 0 else 0,  # 亏损交易标准差
                'total_return_mean': np.mean(a_total_returns),
                'total_return_std': np.std(a_total_returns),
                'max_drawdown_mean': np.mean(a_max_drawdowns),
                'sharpe_ratio_mean': np.mean(a_sharpe_ratios),
                'stock_count': len(a_indices),
                'total_trades': total_trades_a,  # 添加总交易数
                'winning_trades': winning_trades_a,  # 添加盈利交易数
                'profit_trades_count': len(profit_trades_a),  # 盈利交易数
                'loss_trades_count': len(loss_trades_a)  # 亏损交易数
            },
            'strategy_b': {
                'name': '策略B（优化后）',
                'win_rate_mean': overall_win_rate_b,  # 【修复】使用总体胜率
                'win_rate_std': 0,  # 总体胜率没有标准差
                'avg_profit_mean': overall_avg_profit_b,  # 【修复】使用交易级别平均盈利
                'avg_profit_std': np.std(profit_trades_b) if len(profit_trades_b) > 0 else 0,  # 盈利交易标准差
                'avg_loss_mean': overall_avg_loss_b,  # 【修复】使用交易级别平均亏损
                'avg_loss_std': np.std([abs(r) for r in loss_trades_b]) if len(loss_trades_b) > 0 else 0,  # 亏损交易标准差
                'total_return_mean': np.mean(b_total_returns),
                'total_return_std': np.std(b_total_returns),
                'max_drawdown_mean': np.mean(b_max_drawdowns),
                'sharpe_ratio_mean': np.mean(b_sharpe_ratios),
                'stock_count': len(b_indices),
                'total_trades': total_trades_b,  # 添加总交易数
                'winning_trades': winning_trades_b,  # 添加盈利交易数
                'profit_trades_count': len(profit_trades_b),  # 盈利交易数
                'loss_trades_count': len(loss_trades_b)  # 亏损交易数
            },
            'improvement': {
                'win_rate_diff': overall_win_rate_b - overall_win_rate_a,  # 【修复】使用总体胜率差
                'avg_profit_diff': overall_avg_profit_b - overall_avg_profit_a,  # 【修复】使用交易级别平均盈利差
                'avg_loss_diff': overall_avg_loss_b - overall_avg_loss_a,  # 【修复】使用交易级别平均亏损差（注意：亏损减少为正向改进）
                'total_return_diff': np.mean(b_total_returns) - np.mean(a_total_returns),
                'max_drawdown_diff': np.mean(b_max_drawdowns) - np.mean(a_max_drawdowns),
                'sharpe_ratio_diff': np.mean(b_sharpe_ratios) - np.mean(a_sharpe_ratios)
            }
        }
        
        self.comparison_results = comparison
        return comparison
    
    def generate_comparison_report(self):
        """生成对比报告"""
        if not self.comparison_results:
            self.calculate_comparison_stats()
        
        report = []
        report.append("=" * 80)
        report.append("策略对比分析报告")
        report.append("=" * 80)
        report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"对比股票数量: {len(self.comparison_results['common_stocks'])}")
        report.append("")
        
        # 【新增】交易统计信息
        report.append("【交易统计】")
        report.append("-" * 60)
        total_trades_a = self.comparison_results['strategy_a']['total_trades']
        winning_trades_a = self.comparison_results['strategy_a']['winning_trades']
        total_trades_b = self.comparison_results['strategy_b']['total_trades']
        winning_trades_b = self.comparison_results['strategy_b']['winning_trades']
        
        report.append(f"策略A（优化前）:")
        report.append(f"  总交易数: {total_trades_a}")
        report.append(f"  盈利交易: {winning_trades_a}")
        report.append(f"  亏损交易: {total_trades_a - winning_trades_a}")
        report.append("")
        report.append(f"策略B（优化后）:")
        report.append(f"  总交易数: {total_trades_b}")
        report.append(f"  盈利交易: {winning_trades_b}")
        report.append(f"  亏损交易: {total_trades_b - winning_trades_b}")
        report.append("")
        report.append(f"交易数变化: {total_trades_b - total_trades_a:+d}")
        report.append("")
        
        # 核心指标对比
        report.append("【核心指标对比】")
        report.append("-" * 60)
        
        # 胜率对比（增加说明）
        a_win_rate = self.comparison_results['strategy_a']['win_rate_mean']
        b_win_rate = self.comparison_results['strategy_b']['win_rate_mean']
        win_rate_improvement = self.comparison_results['improvement']['win_rate_diff']
        report.append(f"胜率（总体交易胜率）:")
        report.append(f"  策略A（优化前）: {a_win_rate:.2f}%")
        report.append(f"  策略B（优化后）: {b_win_rate:.2f}%")
        report.append(f"  改进幅度: {win_rate_improvement:+.2f}% {'✓' if win_rate_improvement > 0 else '✗'}")
        report.append("")
        
        # 平均盈利对比
        a_avg_profit = self.comparison_results['strategy_a']['avg_profit_mean']
        b_avg_profit = self.comparison_results['strategy_b']['avg_profit_mean']
        profit_improvement = self.comparison_results['improvement']['avg_profit_diff']
        report.append(f"平均盈利（单笔盈利交易平均）:")
        report.append(f"  策略A（优化前）: {a_avg_profit:.2f}%")
        report.append(f"  策略B（优化后）: {b_avg_profit:.2f}%")
        report.append(f"  改进幅度: {profit_improvement:+.2f}% {'✓' if profit_improvement > 0 else '✗'}")
        report.append("")
        
        # 平均亏损对比
        a_avg_loss = self.comparison_results['strategy_a']['avg_loss_mean']
        b_avg_loss = self.comparison_results['strategy_b']['avg_loss_mean']
        loss_improvement = self.comparison_results['improvement']['avg_loss_diff']
        report.append(f"平均亏损（单笔亏损交易平均）:")
        report.append(f"  策略A（优化前）: {a_avg_loss:.2f}%")
        report.append(f"  策略B（优化后）: {b_avg_loss:.2f}%")
        report.append(f"  改进幅度: {loss_improvement:+.2f}% {'✓' if loss_improvement < 0 else '✗'}")
        report.append("")
        
        # 其他重要指标
        report.append("【其他重要指标】")
        report.append("-" * 60)
        
        # 总收益率
        a_total_return = self.comparison_results['strategy_a']['total_return_mean']
        b_total_return = self.comparison_results['strategy_b']['total_return_mean']
        return_improvement = self.comparison_results['improvement']['total_return_diff']
        report.append(f"平均总收益率 (%):")
        report.append(f"  策略A: {a_total_return:.2f}%")
        report.append(f"  策略B: {b_total_return:.2f}%")
        report.append(f"  改进: {return_improvement:+.2f}% {'✓' if return_improvement > 0 else '✗'}")
        report.append("")
        
        # 最大回撤
        a_drawdown = self.comparison_results['strategy_a']['max_drawdown_mean']
        b_drawdown = self.comparison_results['strategy_b']['max_drawdown_mean']
        drawdown_improvement = self.comparison_results['improvement']['max_drawdown_diff']
        report.append(f"平均最大回撤 (%):")
        report.append(f"  策略A: {a_drawdown:.2f}%")
        report.append(f"  策略B: {b_drawdown:.2f}%")
        report.append(f"  改进: {drawdown_improvement:+.2f}% {'✓' if drawdown_improvement < 0 else '✗'}")
        report.append("")
        
        # 夏普比率
        a_sharpe = self.comparison_results['strategy_a']['sharpe_ratio_mean']
        b_sharpe = self.comparison_results['strategy_b']['sharpe_ratio_mean']
        sharpe_improvement = self.comparison_results['improvement']['sharpe_ratio_diff']
        report.append(f"平均夏普比率:")
        report.append(f"  策略A: {a_sharpe:.3f}")
        report.append(f"  策略B: {b_sharpe:.3f}")
        report.append(f"  改进: {sharpe_improvement:+.3f} {'✓' if sharpe_improvement > 0 else '✗'}")
        report.append("")
        
        # 综合评价
        report.append("【综合评价】")
        report.append("-" * 60)
        improvements = 0
        total_metrics = 6
        
        if win_rate_improvement > 0: improvements += 1
        if profit_improvement > 0: improvements += 1
        if loss_improvement < 0: improvements += 1  # 亏损减少为正向改进
        if return_improvement > 0: improvements += 1
        if drawdown_improvement < 0: improvements += 1  # 回撤减少为正向改进
        if sharpe_improvement > 0: improvements += 1
        
        improvement_rate = (improvements / total_metrics) * 100
        report.append(f"优化成功率: {improvements}/{total_metrics} = {improvement_rate:.1f}%")
        
        if improvement_rate >= 80:
            overall_assessment = "策略优化效果显著"
        elif improvement_rate >= 60:
            overall_assessment = "策略优化效果良好"
        elif improvement_rate >= 40:
            overall_assessment = "策略优化效果一般"
        else:
            overall_assessment = "策略优化效果不佳"
        
        report.append(f"综合评价: {overall_assessment}")
        report.append("")
        report.append("=" * 80)
        
        return "\n".join(report)
    
    def extract_trade_returns(self, results_data, strategy_name):
        """提取所有交易的收益率数据"""
        all_trade_returns = []
        
        if not results_data:
            logger.warning(f"{strategy_name} 结果数据为空")
            return all_trade_returns
        
        # 【增强】支持多种字段名格式
        possible_return_fields = [
            '交易收益率(%)',  # 标准字段名
            '收益率',         # 压缩后可能的字段名
            '收益',           # 简化字段名
            'return_pct',     # 英文字段名
            'trade_return',   # 英文交易收益
            'profit_rate'     # 盈利率
        ]
        
        for stock_code, result in results_data.items():
            if not result:
                continue
            
            # 从trade_log字段中提取交易收益率（DataFrame格式）
            trade_log = result.get('trade_log', None)
            if trade_log is not None and isinstance(trade_log, pd.DataFrame) and not trade_log.empty:
                # 【增强】尝试多种字段名
                return_field = None
                for field in possible_return_fields:
                    if field in trade_log.columns:
                        return_field = field
                        break
                
                if return_field:
                    try:
                        trade_returns = trade_log[return_field].dropna().tolist()
                        all_trade_returns.extend(trade_returns)
                        logger.debug(f"{strategy_name} {stock_code}: 从DataFrame提取{len(trade_returns)}条数据 (字段: {return_field})")
                        continue  # 如果找到DataFrame格式的数据，优先使用
                    except Exception as e:
                        logger.debug(f"{strategy_name} {stock_code}: DataFrame数据提取失败: {e}")
            
            # 兼容：也尝试从trades字段中提取（列表格式）
            trades = result.get('trades', [])
            if isinstance(trades, list):
                for trade in trades:
                    if isinstance(trade, dict):
                        # 【增强】尝试多种字段名
                        trade_return = None
                        for field in possible_return_fields:
                            if field in trade:
                                trade_return = trade[field]
                                break
                        
                        if trade_return is not None and isinstance(trade_return, (int, float)) and not pd.isna(trade_return):
                            all_trade_returns.append(trade_return)

        logger.info(f"{strategy_name} 提取到 {len(all_trade_returns)} 条交易收益率数据")
        
        # 【新增】如果没有提取到数据，输出调试信息
        if len(all_trade_returns) == 0:
            logger.warning(f"{strategy_name} 数据提取失败，正在进行详细分析...")
            self._debug_data_structure(results_data, strategy_name)
        
        return all_trade_returns
    
    def _debug_data_structure(self, results_data, strategy_name):
        """调试数据结构，帮助诊断数据提取问题"""
        sample_count = 0
        for stock_code, result in results_data.items():
            if sample_count >= 2:  # 只分析前2个样本
                break
            
            if not result:
                continue
                
            logger.debug(f"{strategy_name} {stock_code} 数据结构分析:")
            
            # 分析 trade_log
            trade_log = result.get('trade_log', None)
            if trade_log is not None:
                if isinstance(trade_log, pd.DataFrame):
                    logger.debug(f"  trade_log (DataFrame): {len(trade_log)} 行, 字段: {list(trade_log.columns)}")
                    if not trade_log.empty:
                        logger.debug(f"  前几行数据: {trade_log.head(2).to_dict()}")
                else:
                    logger.debug(f"  trade_log (非DataFrame): 类型={type(trade_log)}, 内容={trade_log}")
            else:
                logger.debug(f"  trade_log: None")
            
            # 分析 trades
            trades = result.get('trades', [])
            if isinstance(trades, list) and len(trades) > 0:
                logger.debug(f"  trades (列表): {len(trades)} 条记录")
                if isinstance(trades[0], dict):
                    logger.debug(f"  第一条交易字段: {list(trades[0].keys())}")
                    logger.debug(f"  第一条交易内容: {trades[0]}")
            else:
                logger.debug(f"  trades: {trades}")
            
            # 分析结果字段
            logger.debug(f"  结果全部字段: {list(result.keys()) if isinstance(result, dict) else 'Not a dict'}")
            
            sample_count += 1
    
    def plot_pnl_distribution(self, save_path=None, bin_width=1.0):
        """绘制策略盈亏分布图表
        
        Args:
            save_path: 图表保存路径
            bin_width: 区间宽度（百分比），默认1.0表示1%
        """
        if not self.strategy_a_results or not self.strategy_b_results:
            raise ValueError("请先加载两个策略的结果数据")
        
        # 提取交易收益率数据
        returns_a = self.extract_trade_returns(self.strategy_a_results, "策略A")
        returns_b = self.extract_trade_returns(self.strategy_b_results, "策略B")
        
        # 增强错误处理：提供更详细的错误信息
        if not returns_a and not returns_b:
            raise ValueError("无法从任何策略中提取交易收益率数据。请检查数据格式是否正确，确保交易记录包含'交易收益率(%)'字段。")
        elif not returns_a:
            logger.warning("策略A没有有效的交易收益率数据，仅显示策略B的分布")
        elif not returns_b:
            logger.warning("策略B没有有效的交易收益率数据，仅显示策略A的分布")
        
        # 如果两个策略都没有数据，抛出异常
        if not returns_a and not returns_b:
            raise ValueError("无法提取交易收益率数据")

        # 数据验证：确保收益率数据合理
        valid_returns_a = [r for r in returns_a if isinstance(r, (int, float)) and not pd.isna(r) and abs(r) < 1000] if returns_a else []
        valid_returns_b = [r for r in returns_b if isinstance(r, (int, float)) and not pd.isna(r) and abs(r) < 1000] if returns_b else []
        
        # 使用清洗后的数据
        returns_a = valid_returns_a
        returns_b = valid_returns_b
        
        # 设置matplotlib中文字体
        ensure_chinese_font()
        
        # 创建子图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('策略盈亏分布对比图', fontsize=16, fontweight='bold')
        
        # 确定统一的bin范围
        all_returns = returns_a + returns_b
        min_return = min(all_returns)
        max_return = max(all_returns)
        
        # 向下和向上取整到最近的bin_width
        bin_start = np.floor(min_return / bin_width) * bin_width
        bin_end = np.ceil(max_return / bin_width) * bin_width
        
        # 创建bins
        bins = np.arange(bin_start, bin_end + bin_width, bin_width)
        
        # 绘制策略A的分布
        counts_a, _, _ = ax1.hist(returns_a, bins=bins, alpha=0.7, color='#2E86AB', 
                                  edgecolor='black', linewidth=0.5)
        ax1.set_title('策略A（优化前）盈亏分布', fontsize=14, fontweight='bold')
        ax1.set_xlabel('交易收益率 (%)', fontsize=12)
        ax1.set_ylabel('交易次数', fontsize=12)
        ax1.grid(True, alpha=0.3)
        ax1.axvline(x=0, color='red', linestyle='--', alpha=0.8, linewidth=2, label='盈亏平衡线')
        ax1.legend()
        
        # 添加统计信息
        total_trades_a = len(returns_a)
        winning_trades_a = sum(1 for r in returns_a if r > 0)
        losing_trades_a = sum(1 for r in returns_a if r < 0)
        win_rate_a = (winning_trades_a / total_trades_a * 100) if total_trades_a > 0 else 0
        
        info_text_a = f"总交易数: {total_trades_a}\n盈利交易: {winning_trades_a}\n亏损交易: {losing_trades_a}\n胜率: {win_rate_a:.1f}%"
        ax1.text(0.02, 0.98, info_text_a, transform=ax1.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # 绘制策略B的分布
        counts_b, _, _ = ax2.hist(returns_b, bins=bins, alpha=0.7, color='#A23B72', 
                                  edgecolor='black', linewidth=0.5)
        ax2.set_title('策略B（优化后）盈亏分布', fontsize=14, fontweight='bold')
        ax2.set_xlabel('交易收益率 (%)', fontsize=12)
        ax2.set_ylabel('交易次数', fontsize=12)
        ax2.grid(True, alpha=0.3)
        ax2.axvline(x=0, color='red', linestyle='--', alpha=0.8, linewidth=2, label='盈亏平衡线')
        ax2.legend()
        
        # 添加统计信息
        total_trades_b = len(returns_b)
        winning_trades_b = sum(1 for r in returns_b if r > 0)
        losing_trades_b = sum(1 for r in returns_b if r < 0)
        win_rate_b = (winning_trades_b / total_trades_b * 100) if total_trades_b > 0 else 0
        
        info_text_b = f"总交易数: {total_trades_b}\n盈利交易: {winning_trades_b}\n亏损交易: {losing_trades_b}\n胜率: {win_rate_b:.1f}%"
        ax2.text(0.02, 0.98, info_text_b, transform=ax2.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # 统一Y轴范围
        max_count = max(max(counts_a) if len(counts_a) > 0 else 0, 
                       max(counts_b) if len(counts_b) > 0 else 0)
        ax1.set_ylim(0, max_count * 1.1)
        ax2.set_ylim(0, max_count * 1.1)
        
        # 统一X轴范围
        ax1.set_xlim(bin_start, bin_end)
        ax2.set_xlim(bin_start, bin_end)
        
        plt.tight_layout()
        
        # 保存图表
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            # print(f"盈亏分布图已保存至: {save_path}")  # 注释以提升性能
        
        plt.show()
        
        # 打印详细统计
        # print("\n" + "="*60)  # 注释以提升性能
        # print("盈亏分布统计对比")  # 注释以提升性能
        # print("="*60)  # 注释以提升性能
        # print(f"策略A - 总交易: {total_trades_a}, 盈利: {winning_trades_a}, 亏损: {losing_trades_a}, 胜率: {win_rate_a:.1f}%")  # 注释以提升性能
        # print(f"策略B - 总交易: {total_trades_b}, 盈利: {winning_trades_b}, 亏损: {losing_trades_b}, 胜率: {win_rate_b:.1f}%")  # 注释以提升性能
        # print(f"交易数变化: {total_trades_b - total_trades_a:+d}")  # 注释以提升性能
        # print(f"胜率变化: {win_rate_b - win_rate_a:+.1f}%")  # 注释以提升性能
        # print("="*60)  # 注释以提升性能
    
    def plot_comparison_charts(self, save_path=None):
        """绘制对比图表"""
        if not self.comparison_results:
            self.calculate_comparison_stats()
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('策略对比分析图表', fontsize=16, fontweight='bold')
        
        # 准备数据
        metrics = ['胜率', '平均盈利', '平均亏损', '总收益率', '最大回撤', '夏普比率']
        strategy_a_values = [
            self.comparison_results['strategy_a']['win_rate_mean'],
            self.comparison_results['strategy_a']['avg_profit_mean'],
            abs(self.comparison_results['strategy_a']['avg_loss_mean']),  # 取绝对值便于比较
            self.comparison_results['strategy_a']['total_return_mean'],
            abs(self.comparison_results['strategy_a']['max_drawdown_mean']),  # 取绝对值便于比较
            self.comparison_results['strategy_a']['sharpe_ratio_mean']
        ]
        strategy_b_values = [
            self.comparison_results['strategy_b']['win_rate_mean'],
            self.comparison_results['strategy_b']['avg_profit_mean'],
            abs(self.comparison_results['strategy_b']['avg_loss_mean']),  # 取绝对值便于比较
            self.comparison_results['strategy_b']['total_return_mean'],
            abs(self.comparison_results['strategy_b']['max_drawdown_mean']),  # 取绝对值便于比较
            self.comparison_results['strategy_b']['sharpe_ratio_mean']
        ]
        
        colors = ['#2E86AB', '#A23B72']
        
        # 绘制各项指标对比
        for i, (ax, metric, a_val, b_val) in enumerate(zip(axes.flat, metrics, strategy_a_values, strategy_b_values)):
            x_pos = [0, 1]
            values = [a_val, b_val]
            bars = ax.bar(x_pos, values, color=colors, alpha=0.7, width=0.6)
            
            # 添加数值标签
            for j, (bar, val) in enumerate(zip(bars, values)):
                height = bar.get_height()
                if metric in ['胜率', '平均盈利', '平均亏损', '总收益率', '最大回撤']:
                    label = f'{val:.2f}%'
                else:
                    label = f'{val:.3f}'
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       label, ha='center', va='bottom', fontweight='bold')
            
            ax.set_title(metric, fontsize=12, fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(['策略A\n(优化前)', '策略B\n(优化后)'])
            ax.grid(True, alpha=0.3)
            
            # 设置Y轴格式
            if metric in ['胜率', '平均盈利', '平均亏损', '总收益率', '最大回撤']:
                ax.set_ylabel('百分比 (%)')
            else:
                ax.set_ylabel('比率')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            # print(f"图表已保存至: {save_path}")  # 注释以提升性能
        
        plt.show()
    
    def export_detailed_comparison(self, output_path):
        """导出详细对比数据到CSV"""
        if not self.strategy_a_results or not self.strategy_b_results:
            raise ValueError("请先加载两个策略的结果数据")
        
        # 构建详细对比数据
        comparison_data = []
        common_stocks = set(self.strategy_a_results.keys()) & set(self.strategy_b_results.keys())
        
        for stock_code in common_stocks:
            result_a = self.strategy_a_results[stock_code]
            result_b = self.strategy_b_results[stock_code]
            
            if not result_a or not result_b:
                continue
            
            # 策略A数据
            a_trade_stats = result_a.get('trade_stats', {})
            a_win_rate = result_a.get('win_rate', 0) * 100
            a_avg_profit = a_trade_stats.get('avg_profit', 0) * 100
            a_avg_loss = a_trade_stats.get('avg_loss', 0) * 100
            a_total_return = result_a.get('total_return', 0) * 100
            a_max_drawdown = result_a.get('max_drawdown', 0) * 100
            a_sharpe_ratio = result_a.get('sharpe_ratio', 0)
            
            # 策略B数据
            b_trade_stats = result_b.get('trade_stats', {})
            b_win_rate = result_b.get('win_rate', 0) * 100
            b_avg_profit = b_trade_stats.get('avg_profit', 0) * 100
            b_avg_loss = b_trade_stats.get('avg_loss', 0) * 100
            b_total_return = result_b.get('total_return', 0) * 100
            b_max_drawdown = result_b.get('max_drawdown', 0) * 100
            b_sharpe_ratio = result_b.get('sharpe_ratio', 0)
            
            # 计算改进
            win_rate_improvement = b_win_rate - a_win_rate
            profit_improvement = b_avg_profit - a_avg_profit
            loss_improvement = b_avg_loss - a_avg_loss
            return_improvement = b_total_return - a_total_return
            drawdown_improvement = b_max_drawdown - a_max_drawdown
            sharpe_improvement = b_sharpe_ratio - a_sharpe_ratio
            
            comparison_data.append({
                '股票代码': stock_code,
                '策略A_胜率(%)': round(a_win_rate, 2),
                '策略B_胜率(%)': round(b_win_rate, 2),
                '胜率改进(%)': round(win_rate_improvement, 2),
                '策略A_平均盈利(%)': round(a_avg_profit, 2),
                '策略B_平均盈利(%)': round(b_avg_profit, 2),
                '盈利改进(%)': round(profit_improvement, 2),
                '策略A_平均亏损(%)': round(a_avg_loss, 2),
                '策略B_平均亏损(%)': round(b_avg_loss, 2),
                '亏损改进(%)': round(loss_improvement, 2),
                '策略A_总收益(%)': round(a_total_return, 2),
                '策略B_总收益(%)': round(b_total_return, 2),
                '收益改进(%)': round(return_improvement, 2),
                '策略A_最大回撤(%)': round(a_max_drawdown, 2),
                '策略B_最大回撤(%)': round(b_max_drawdown, 2),
                '回撤改进(%)': round(drawdown_improvement, 2),
                '策略A_夏普比率': round(a_sharpe_ratio, 3),
                '策略B_夏普比率': round(b_sharpe_ratio, 3),
                '夏普改进': round(sharpe_improvement, 3)
            })
        
        # 保存到CSV
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('收益改进(%)', ascending=False)  # 按收益改进排序
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        # print(f"详细对比数据已导出至: {output_path}")  # 注释以提升性能
        
        return df


def main():
    """主函数 - 示例用法"""
    print("策略对比分析器示例")
    print("=" * 50)
    
    # 创建分析器实例
    analyzer = StrategyComparisonAnalyzer()
    
    # 示例：加载模拟数据（实际使用时替换为真实数据路径）
    print("请提供两个策略的回测结果文件路径：")
    print("1. 可以是pickle格式的multi_results文件")
    print("2. 可以是json格式的结果文件")
    print("3. 也可以直接在代码中加载数据")
    
    # 示例用法说明
    print("\n使用示例：")
    print("# 从文件加载")
    print("analyzer.load_strategy_from_file('strategy_a_results.pkl', 'A', 'pickle')")
    print("analyzer.load_strategy_from_file('strategy_b_results.pkl', 'B', 'pickle')")
    print("")
    print("# 生成报告")
    print("report = analyzer.generate_comparison_report()")
    print("print(report)")
    print("")
    print("# 绘制图表")
    print("analyzer.plot_comparison_charts('comparison_charts.png')")
    print("")
    print("# 导出详细数据")
    print("analyzer.export_detailed_comparison('detailed_comparison.csv')")


if __name__ == "__main__":
    main() 
