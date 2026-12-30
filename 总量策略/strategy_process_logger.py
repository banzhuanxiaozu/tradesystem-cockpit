"""
策略过程记录脚本
记录当前默认策略的所有过程，包括买入、止盈、止损、卖出等动作
保持第三列第四列不变，第一列和第二列改成策略过程记录
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys

# 添加系统路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def log_strategy_process(stock_code, date, action_type, price, details, third_col_value=None, fourth_col_value=None):
    """
    记录策略过程
    
    参数:
    - stock_code: 股票代码
    - date: 日期
    - action_type: 动作类型（买入/保证盈利触发/止损/跟踪止盈/期末平仓）
    - price: 执行价格
    - details: 详细信息
    - third_col_value: 第三列的值（保持不变）
    - fourth_col_value: 第四列的值（保持不变）
    """
    
    # 创建策略过程记录
    process_record = {
        '策略动作': action_type,
        '动作详情': f"{stock_code} | {date} | 价格:{price:.2f} | {details}",
        '第三列': third_col_value if third_col_value is not None else "保持原值",
        '第四列': fourth_col_value if fourth_col_value is not None else "保持原值"
    }
    
    return process_record

class StrategyProcessRecorder:
    """策略过程记录器"""
    
    def __init__(self):
        self.process_records = []
        self.current_positions = {}  # 记录当前持仓状态
    
    def record_buy_signal(self, stock_code, date, price, signal_type, buy_conditions, third_col=None, fourth_col=None):
        """记录买入信号"""
        details = f"触发{signal_type}买入 | 条件:{buy_conditions}"
        record = log_strategy_process(
            stock_code, date, "买入信号触发", price, details, third_col, fourth_col
        )
        self.process_records.append(record)
        
        # 更新持仓状态
        self.current_positions[stock_code] = {
            'buy_date': date,
            'buy_price': price,
            'has_triggered_profit_guarantee': False,
            'profit_guarantee_price': 0,
            'position_status': '持仓中'
        }
        
        return record
    
    def record_profit_guarantee_trigger(self, stock_code, date, price, target_price, sell_ratio, third_col=None, fourth_col=None):
        """记录保证盈利触发"""
        details = f"达到保证盈利目标价{target_price:.2f} | 卖出比例:{sell_ratio}%"
        record = log_strategy_process(
            stock_code, date, "保证盈利触发", price, details, third_col, fourth_col
        )
        self.process_records.append(record)
        
        # 更新持仓状态
        if stock_code in self.current_positions:
            self.current_positions[stock_code]['has_triggered_profit_guarantee'] = True
            self.current_positions[stock_code]['profit_guarantee_price'] = target_price
            if sell_ratio == 100:
                self.current_positions[stock_code]['position_status'] = '已清仓'
            else:
                self.current_positions[stock_code]['position_status'] = '部分减仓'
        
        return record
    
    def record_stop_loss(self, stock_code, date, price, stop_loss_price, reason, third_col=None, fourth_col=None):
        """记录止损"""
        details = f"触发止损 | 止损线:{stop_loss_price:.2f} | 原因:{reason}"
        record = log_strategy_process(
            stock_code, date, "止损执行", price, details, third_col, fourth_col
        )
        self.process_records.append(record)
        
        # 更新持仓状态
        if stock_code in self.current_positions:
            self.current_positions[stock_code]['position_status'] = '止损出局'
        
        return record
    
    def record_trailing_take_profit(self, stock_code, date, price, trailing_line, third_col=None, fourth_col=None):
        """记录跟踪止盈"""
        details = f"触发跟踪止盈 | 跟踪线:{trailing_line:.2f} | 清仓"
        record = log_strategy_process(
            stock_code, date, "跟踪止盈", price, details, third_col, fourth_col
        )
        self.process_records.append(record)
        
        # 更新持仓状态
        if stock_code in self.current_positions:
            self.current_positions[stock_code]['position_status'] = '跟踪止盈出局'
        
        return record
    
    def record_forced_liquidation(self, stock_code, date, price, reason="回测结束", third_col=None, fourth_col=None):
        """记录强制平仓"""
        details = f"强制平仓 | 原因:{reason}"
        record = log_strategy_process(
            stock_code, date, "期末平仓", price, details, third_col, fourth_col
        )
        self.process_records.append(record)
        
        # 更新持仓状态
        if stock_code in self.current_positions:
            self.current_positions[stock_code]['position_status'] = '强制平仓'
        
        return record
    
    def record_ao_adx_optimization(self, stock_code, date, price, ao_days, adx_value, third_col=None, fourth_col=None):
        """记录AO+ADX优化条件触发"""
        details = f"AO连续{ao_days}天下降且ADX<={adx_value} | 优化清仓"
        record = log_strategy_process(
            stock_code, date, "优化条件触发", price, details, third_col, fourth_col
        )
        self.process_records.append(record)
        
        # 更新持仓状态
        if stock_code in self.current_positions:
            self.current_positions[stock_code]['position_status'] = '优化条件出局'
        
        return record
    
    def get_process_summary(self, stock_code=None):
        """获取过程摘要"""
        if stock_code:
            records = [r for r in self.process_records if stock_code in r['动作详情']]
        else:
            records = self.process_records
        
        summary = {
            '总记录数': len(records),
            '买入次数': len([r for r in records if r['策略动作'] == '买入信号触发']),
            '保证盈利触发次数': len([r for r in records if r['策略动作'] == '保证盈利触发']),
            '止损次数': len([r for r in records if r['策略动作'] == '止损执行']),
            '跟踪止盈次数': len([r for r in records if r['策略动作'] == '跟踪止盈']),
            '优化条件次数': len([r for r in records if r['策略动作'] == '优化条件触发']),
            '强制平仓次数': len([r for r in records if r['策略动作'] == '期末平仓'])
        }
        
        return summary
    
    def export_to_dataframe(self):
        """导出为DataFrame"""
        if not self.process_records:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.process_records)
        return df
    
    def export_to_csv(self, filename):
        """导出为CSV文件"""
        df = self.export_to_dataframe()
        if not df.empty:
            df.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"策略过程记录已导出到: {filename}")
        else:
            print("没有记录可导出")
    
    def clear_records(self):
        """清空记录"""
        self.process_records = []
        self.current_positions = {}

def demo_strategy_process_logging():
    """演示策略过程记录功能"""
    
    recorder = StrategyProcessRecorder()
    
    # 模拟策略过程
    stock_code = "000001"
    
    # 1. 买入信号
    recorder.record_buy_signal(
        stock_code, "2024-01-15", 10.50, 
        "33信号", "33信号=1且总量条件满足", 
        "原第三列值", "原第四列值"
    )
    
    # 2. 保证盈利触发
    recorder.record_profit_guarantee_trigger(
        stock_code, "2024-01-20", 12.30, 
        12.20, 50, 
        "原第三列值", "原第四列值"
    )
    
    # 3. 跟踪止盈
    recorder.record_trailing_take_profit(
        stock_code, "2024-01-25", 11.80, 
        11.85, 
        "原第三列值", "原第四列值"
    )
    
    # 另一只股票的完整流程
    stock_code2 = "000002"
    
    # 买入
    recorder.record_buy_signal(
        stock_code2, "2024-02-01", 8.20, 
        "启动突破信号", "启动突破信号=1", 
        "原第三列值", "原第四列值"
    )
    
    # 止损
    recorder.record_stop_loss(
        stock_code2, "2024-02-05", 7.50, 
        7.60, "收盘价低于动量止损线", 
        "原第三列值", "原第四列值"
    )
    
    # 第三只股票 - AO+ADX优化
    stock_code3 = "000003"
    
    recorder.record_buy_signal(
        stock_code3, "2024-03-01", 15.00, 
        "33信号", "33信号=1", 
        "原第三列值", "原第四列值"
    )
    
    recorder.record_ao_adx_optimization(
        stock_code3, "2024-03-05", 14.20, 
        2, 35, 
        "原第三列值", "原第四列值"
    )
    
    # 打印摘要
    print("=== 策略过程记录摘要 ===")
    summary = recorder.get_process_summary()
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    print("\n=== 详细记录 ===")
    df = recorder.export_to_dataframe()
    print(df.to_string(index=False))
    
    # 导出CSV
    output_file = "strategy_process_log.csv"
    recorder.export_to_csv(output_file)
    
    return recorder

if __name__ == "__main__":
    # 运行演示
    recorder = demo_strategy_process_logging()
    
    print("\n=== 使用说明 ===")
    print("1. 创建StrategyProcessRecorder实例")
    print("2. 在策略回测过程中调用对应的记录方法:")
    print("   - record_buy_signal(): 记录买入信号")
    print("   - record_profit_guarantee_trigger(): 记录保证盈利触发")
    print("   - record_stop_loss(): 记录止损")
    print("   - record_trailing_take_profit(): 记录跟踪止盈")
    print("   - record_ao_adx_optimization(): 记录AO+ADX优化条件")
    print("   - record_forced_liquidation(): 记录强制平仓")
    print("3. 使用export_to_csv()导出结果")
    print("4. 第一列和第二列记录策略过程，第三列第四列保持原值")