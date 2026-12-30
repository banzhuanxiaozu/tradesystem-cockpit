# -*- coding: utf-8 -*-
"""
回测调试器模块
提供详细的买卖信号判断过程记录和分析功能
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional
import json
import os


class BacktestDebugger:
    """回测调试信息记录器"""
    
    def __init__(self, stock_code: str, enable_debug: bool = False):
        """
        初始化调试器
        
        Args:
            stock_code: 股票代码
            enable_debug: 是否启用调试模式
        """
        self.stock_code = stock_code
        self.enable_debug = enable_debug
        self.debug_records = []  # 存储调试记录
        self.daily_records = {}  # 按日期索引的记录
        
    def record_signal_check(self, date: str, signal_type: str, 
                          conditions: List[Dict], condition_results: List[bool],
                          final_signal: int, stock_data: Dict = None):
        """
        记录信号检查过程
        
        Args:
            date: 日期
            signal_type: 信号类型 ('buy' 或 'sell')
            conditions: 条件列表
            condition_results: 条件判断结果列表
            final_signal: 最终信号 (0或1)
            stock_data: 当日股票数据
        """
        if not self.enable_debug:
            return
            
        record = {
            'date': date,
            'signal_type': signal_type,
            'stock_code': self.stock_code,
            'conditions': [],
            'final_signal': final_signal,
            'stock_data': stock_data or {}
        }
        
        # 记录每个条件的详细信息
        for i, (condition, result) in enumerate(zip(conditions, condition_results)):
            condition_record = {
                'index': i,
                'condition': condition,
                'result': result,
                'description': self._format_condition_description(condition, result, stock_data)
            }
            record['conditions'].append(condition_record)
        
        # 判断最终结果原因
        record['result_reason'] = self._analyze_result_reason(conditions, condition_results, final_signal)
        
        self.debug_records.append(record)
        if date not in self.daily_records:
            self.daily_records[date] = []
        self.daily_records[date].append(record)
        
    def record_market_condition_check(self, date: str, condition_type: str,
                                    condition_met: bool, details: Dict):
        """
        记录市场条件检查
        
        Args:
            date: 日期
            condition_type: 条件类型 ('market' 或 'industry')
            condition_met: 条件是否满足
            details: 详细信息
        """
        if not self.enable_debug:
            return
            
        if date not in self.daily_records:
            self.daily_records[date] = []
            
        # 查找当日记录并添加市场条件信息
        for record in self.daily_records[date]:
            if not hasattr(record, 'market_conditions'):
                record['market_conditions'] = {}
            record['market_conditions'][condition_type] = {
                'met': condition_met,
                'details': details
            }
    
    def _format_condition_description(self, condition: Dict, result: bool, stock_data: Dict) -> str:
        """格式化条件描述"""
        try:
            indicator1 = condition.get('indicator1', '')
            condition_type = condition.get('condition', '')
            indicator2 = condition.get('indicator2', '')
            use_value = condition.get('use_value', False)
            value = condition.get('value', 0)
            
            status = "[OK]" if result else "[ERROR]"
            
            if use_value:
                actual_value = stock_data.get(indicator1, 'N/A')
                if condition_type == "大于":
                    return f"{status} {indicator1}({actual_value}) > {value}"
                elif condition_type == "小于":
                    return f"{status} {indicator1}({actual_value}) < {value}"
                elif condition_type == "等于":
                    return f"{status} {indicator1}({actual_value}) == {value}"
                elif condition_type == "大于等于":
                    return f"{status} {indicator1}({actual_value}) >= {value}"
                elif condition_type == "小于等于":
                    return f"{status} {indicator1}({actual_value}) <= {value}"
            else:
                value1 = stock_data.get(indicator1, 'N/A')
                value2 = stock_data.get(indicator2, 'N/A')
                if condition_type == "大于":
                    return f"{status} {indicator1}({value1}) > {indicator2}({value2})"
                elif condition_type == "小于":
                    return f"{status} {indicator1}({value1}) < {indicator2}({value2})"
                elif condition_type == "等于":
                    return f"{status} {indicator1}({value1}) == {indicator2}({value2})"
                elif condition_type == "大于等于":
                    return f"{status} {indicator1}({value1}) >= {indicator2}({value2})"
                elif condition_type == "小于等于":
                    return f"{status} {indicator1}({value1}) <= {indicator2}({value2})"
                    
            return f"{status} {indicator1} {condition_type} {indicator2 if not use_value else value}"
        except Exception as e:
            return f"[ERROR] 条件描述格式化失败: {str(e)}"
    
    def _analyze_result_reason(self, conditions: List[Dict], results: List[bool], final_signal: int) -> str:
        """分析最终结果原因"""
        if not conditions:
            return "无条件设置"
            
        satisfied_count = sum(results)
        total_count = len(results)
        
        if final_signal == 1:
            return f"信号触发 ({satisfied_count}/{total_count} 条件满足)"
        else:
            failed_conditions = []
            for i, (condition, result) in enumerate(zip(conditions, results)):
                if not result:
                    indicator1 = condition.get('indicator1', f'条件{i+1}')
                    failed_conditions.append(indicator1)
            
            if failed_conditions:
                return f"信号未触发 - 不满足条件: {', '.join(failed_conditions[:3])}"
            else:
                return "信号未触发 - 其他原因"
    
    def get_daily_debug_info(self, date: str) -> str:
        """获取指定日期的调试信息格式化文本"""
        if not self.enable_debug or date not in self.daily_records:
            return f"日期 {date} 无调试信息"
            
        records = self.daily_records[date]
        lines = []
        lines.append(f"=== {date} {self.stock_code} 调试信息 ===")
        
        for record in records:
            signal_type = record['signal_type']
            
            if signal_type == 'third_high_status':
                # 第三次创新高策略状态信息
                lines.append(f"\n[第三次创新高策略状态]")
                lines.append(f"- 突破计数: {record['breakthrough_count']}")
                lines.append(f"- 首次高点: {record['first_high']:.2f}")
                lines.append(f"- 二次高点: {record['second_high']:.2f}")
                lines.append(f"- 等待第三次: {record['waiting_for_third']}")
                lines.append(f"- 当前持仓: {record['current_position']}")
                if record['operation']:
                    lines.append(f"- 操作: {record['operation']}")
                if record['reason']:
                    lines.append(f"- 原因: {record['reason']}")
                    
                # 显示当日关键数据
                stock_data = record.get('stock_data', {})
                if stock_data:
                    key_data = []
                    for key in ['收盘', '最高', '开盘']:
                        if key in stock_data:
                            value = stock_data[key]
                            if isinstance(value, (int, float)):
                                key_data.append(f"{key}:{value:.2f}")
                    if key_data:
                        lines.append(f"- 关键价格: {' | '.join(key_data)}")
            
            elif signal_type == 'third_high_buy':
                # 第三次创新高买入信号
                lines.append(f"\n[第三次创新高买入信号]")
                lines.append(f"- 当日最高价: {record['high_price']:.2f}")
                lines.append(f"- 目标买入价: {record['target_buy_price']:.2f}")
                lines.append(f"- 实际买入价: {record['actual_buy_price']:.2f}")
                lines.append(f"- 买入股数: {record['shares']}")
                lines.append(f"- 结果: {record['result_reason']}")
            
            else:
                # 原有的信号检查逻辑
                signal_type_name = "买入信号检查" if signal_type == 'buy' else "卖出信号检查"
                lines.append(f"\n[{signal_type_name}]")
                
                # 显示当日关键数据
                stock_data = record.get('stock_data', {})
                if stock_data:
                    key_indicators = ['收盘', 'MA5', 'MA30', 'RSI6', 'ADX']
                    data_line = []
                    for indicator in key_indicators:
                        if indicator in stock_data:
                            value = stock_data[indicator]
                            if isinstance(value, (int, float)):
                                data_line.append(f"{indicator}:{value:.2f}")
                            else:
                                data_line.append(f"{indicator}:{value}")
                    if data_line:
                        lines.append(f"关键数据: {' | '.join(data_line)}")
                
                # 显示条件检查结果
                if 'conditions' in record:
                    for condition_record in record['conditions']:
                        lines.append(f"- {condition_record['description']}")
                
                # 显示市场条件
                if 'market_conditions' in record:
                    market_cond = record['market_conditions']
                    for cond_type, cond_info in market_cond.items():
                        status = "[OK]" if cond_info['met'] else "[ERROR]"
                        cond_name = "市场条件" if cond_type == 'market' else "行业条件"
                        lines.append(f"- {status} {cond_name}: {cond_info['details']}")
                
                # 显示最终结果
                if 'result_reason' in record:
                    lines.append(f"结果: {record['result_reason']}")
        
        return '\n'.join(lines)
    
    def export_debug_report(self, output_file: str = None) -> str:
        """导出完整调试报告"""
        if not self.enable_debug:
            return "调试模式未启用"
            
        if not output_file:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"{self.stock_code}_debug_report_{timestamp}.txt"
        
        lines = []
        lines.append(f"=== {self.stock_code} 回测调试报告 ===")
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"总记录数: {len(self.debug_records)}")
        lines.append(f"覆盖日期: {len(self.daily_records)} 天\n")
        
        # 按日期排序输出
        for date in sorted(self.daily_records.keys()):
            lines.append(self.get_daily_debug_info(date))
            lines.append("")  # 空行分隔
        
        content = '\n'.join(lines)
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(content)
            return f"调试报告已导出到: {output_file}"
        except Exception as e:
            return f"导出失败: {str(e)}"
    
    def get_summary_stats(self) -> Dict:
        """获取调试信息统计摘要"""
        if not self.enable_debug:
            return {"error": "调试模式未启用"}
            
        stats = {
            "total_days": len(self.daily_records),
            "total_records": len(self.debug_records),
            "buy_signals": 0,
            "sell_signals": 0,
            "triggered_signals": 0,
            "failed_signals": 0
        }
        
        for record in self.debug_records:
            if record['signal_type'] == 'buy':
                stats['buy_signals'] += 1
            else:
                stats['sell_signals'] += 1
                
            if record['final_signal'] == 1:
                stats['triggered_signals'] += 1
            else:
                stats['failed_signals'] += 1
        
        return stats
    
    def record_third_high_status(self, date: str, stock_data: Dict, 
                               breakthrough_count: int, first_high: float, second_high: float,
                               waiting_for_third: bool, current_position: int, operation: str = "", reason: str = ""):
        """
        记录第三次创新高策略的详细状态信息
        
        Args:
            date: 日期
            stock_data: 当日股票数据
            breakthrough_count: 突破计数
            first_high: 首次高点
            second_high: 二次高点
            waiting_for_third: 是否等待第三次
            current_position: 当前持仓
            operation: 操作类型
            reason: 操作原因
        """
        if not self.enable_debug:
            return
            
        record = {
            'date': date,
            'signal_type': 'third_high_status',
            'stock_code': self.stock_code,
            'stock_data': stock_data,
            'breakthrough_count': breakthrough_count,
            'first_high': first_high,
            'second_high': second_high,
            'waiting_for_third': waiting_for_third,
            'current_position': current_position,
            'operation': operation,
            'reason': reason,
            'final_signal': 0  # 状态记录，无信号
        }
        
        self.debug_records.append(record)
        if date not in self.daily_records:
            self.daily_records[date] = []
        self.daily_records[date].append(record)
    
    def record_third_high_buy_signal(self, date: str, stock_data: Dict,
                                   high_price: float, target_buy_price: float, 
                                   actual_buy_price: float, shares: int):
        """
        记录第三次创新高买入信号详情
        
        Args:
            date: 日期
            stock_data: 当日股票数据
            high_price: 当日最高价
            target_buy_price: 目标买入价
            actual_buy_price: 实际买入价
            shares: 买入股数
        """
        if not self.enable_debug:
            return
            
        record = {
            'date': date,
            'signal_type': 'third_high_buy',
            'stock_code': self.stock_code,
            'stock_data': stock_data,
            'high_price': high_price,
            'target_buy_price': target_buy_price,
            'actual_buy_price': actual_buy_price,
            'shares': shares,
            'final_signal': 1,
            'result_reason': f"第三次创新高买入: 最高价={high_price:.2f}, 目标买入价={target_buy_price:.2f}, 实际买入价={actual_buy_price:.2f}, 股数={shares}"
        }
        
        self.debug_records.append(record)
        if date not in self.daily_records:
            self.daily_records[date] = []
        self.daily_records[date].append(record)

    def clear_records(self):
        """清空调试记录"""
        self.debug_records = []
        self.daily_records = {}


class DebuggerManager:
    """调试器管理器 - 管理多个股票的调试器"""
    
    def __init__(self):
        self.debuggers = {}  # stock_code -> BacktestDebugger
        self.global_enable_debug = False
    
    def set_debug_mode(self, enable: bool):
        """设置全局调试模式"""
        self.global_enable_debug = enable
        for debugger in self.debuggers.values():
            debugger.enable_debug = enable
    
    def get_debugger(self, stock_code: str) -> BacktestDebugger:
        """获取指定股票的调试器"""
        if stock_code not in self.debuggers:
            self.debuggers[stock_code] = BacktestDebugger(
                stock_code, self.global_enable_debug
            )
        return self.debuggers[stock_code]
    
    def export_all_reports(self, output_dir: str = "debug_reports") -> List[str]:
        """导出所有股票的调试报告"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        results = []
        for stock_code, debugger in self.debuggers.items():
            if debugger.enable_debug:
                output_file = os.path.join(output_dir, f"{stock_code}_debug_report.txt")
                result = debugger.export_debug_report(output_file)
                results.append(result)
        
        return results
    
    def get_global_summary(self) -> Dict:
        """获取全局调试统计摘要"""
        summary = {
            "total_stocks": len(self.debuggers),
            "debug_enabled_stocks": 0,
            "total_days": 0,
            "total_signals": 0,
            "triggered_signals": 0,
            "stocks_stats": {}
        }
        
        for stock_code, debugger in self.debuggers.items():
            if debugger.enable_debug:
                summary["debug_enabled_stocks"] += 1
                stats = debugger.get_summary_stats()
                summary["stocks_stats"][stock_code] = stats
                summary["total_days"] += stats.get("total_days", 0)
                summary["total_signals"] += stats.get("total_records", 0)
                summary["triggered_signals"] += stats.get("triggered_signals", 0)
        
        return summary