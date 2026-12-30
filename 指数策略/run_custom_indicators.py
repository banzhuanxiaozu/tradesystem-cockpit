from technical_indicators import TechnicalIndicatorCalculator
from custom_indicators import register_custom_indicators
import pandas as pd
import os
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

def main():
    print("开始计算中证指数技术指标...")
    
    # 创建计算器实例
    calculator = TechnicalIndicatorCalculator()
    
    # 注册自定义技术指标
    register_custom_indicators(calculator)
    
    # 输出要计算的指标列表
    print("将计算以下技术指标:")
    print("1. SMA - 平滑移动平均线 (SMA5, SMA10, SMA20, SMA60)")
    print("2. MA - 简单移动平均线 (MA5, MA10, MA20, MA30, MA60, MA200)")
    print("3. ADX - 平均趋向指标")
    print("4. STDBIAS - 标准化乖离率")
    print("5. TREND - 趋势判断")
    print("6. STATE - 趋势状态")
    print("7. MAADXSTATE - ADX均线距离")
    print("8. LIQUIDITY_SCORE - 流动性中枢")
    
    # 询问用户是处理单个指数还是所有指数
    process_all = input("\n是否处理所有指数? (y/n): ").lower().strip() == 'y'
    
    if process_all:
        # 处理所有指数
        print("开始处理所有中证指数...")
        calculator.process_all_indices()
        print("所有指数的技术指标计算完成!")
    else:
        # 处理单个指数
        index_code = input("请输入指数代码 (例如 399001): ").strip()
        index_name = input("请输入指数名称 (例如 深证成指): ").strip()
        
        print(f"正在加载 {index_name}({index_code}) 的数据...")
        df = calculator.load_index_data(index_code=index_code, index_name=index_name)
        
        if df.empty:
            print(f"未能加载 {index_name}({index_code}) 的数据，请检查指数代码和名称是否正确。")
            return
        
        # 计算指标
        print("正在计算技术指标...")
        result_df = calculator.calculate_indicators(df)
        
        # 保存结果
        calculator.save_results(result_df, index_code=index_code, index_name=index_name)
        
        # 询问是否绘制图表
        plot_charts = input("\n是否绘制指标图表? (y/n): ").lower().strip() == 'y'
        
        if plot_charts:
            # 设置时间范围
            time_range = input("\n显示最近多少天的数据? (例如 90, 180, 365): ")
            try:
                days = int(time_range)
                start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
                
                # 绘制各个指标图表
                print("正在绘制图表...")
                
                # MA系列对比图
                plt.figure(figsize=(14, 7))
                plt.plot(result_df['date'], result_df['close'], label='收盘价')
                plt.plot(result_df['date'], result_df['MA5'], label='MA5')
                plt.plot(result_df['date'], result_df['MA20'], label='MA20')
                plt.plot(result_df['date'], result_df['MA60'], label='MA60')
                plt.plot(result_df['date'], result_df['MA200'], label='MA200')
                plt.title(f"{index_name} - 移动平均线对比")
                plt.xlabel('日期')
                plt.ylabel('价格')
                plt.legend()
                plt.grid(True)
                
                # 保存MA对比图
                ma_chart_file = os.path.join(calculator.output_dir, f"{index_code}_{index_name}_MA_Compare.png")
                plt.savefig(ma_chart_file, dpi=300)
                print(f"已保存MA对比图表到: {ma_chart_file}")
                plt.close()
                
                # 绘制SMA图表
                calculator.plot_indicator(result_df, "SMA20", start_date=start_date)
                
                # 绘制ADX图表
                calculator.plot_indicator(result_df, "ADX", start_date=start_date)
                
                # 绘制STDBIAS图表
                calculator.plot_indicator(result_df, "STDBIAS", start_date=start_date)
                
                # 绘制趋势判断图表
                calculator.plot_indicator(result_df, "TREND", start_date=start_date)
                
                # 绘制趋势状态图表
                calculator.plot_indicator(result_df, "STATE", start_date=start_date)
                
                # 绘制ADX均线距离图表
                calculator.plot_indicator(result_df, "MAADXSTATE", start_date=start_date)
                
                # 绘制流动性中枢图表
                calculator.plot_indicator(result_df, "LIQUIDITY_SCORE", start_date=start_date)
                
                # 绘制趋势判断与价格组合图
                plt.figure(figsize=(14, 10))
                
                # 第一个子图：价格和MA
                ax1 = plt.subplot(3, 1, 1)
                ax1.plot(result_df['date'], result_df['close'], label='收盘价')
                ax1.plot(result_df['date'], result_df['MA20'], label='MA20')
                ax1.plot(result_df['date'], result_df['MA30'], label='MA30')
                ax1.set_title(f"{index_name} - 价格与趋势指标")
                ax1.set_ylabel('价格')
                ax1.legend()
                ax1.grid(True)
                
                # 第二个子图：TREND
                ax2 = plt.subplot(3, 1, 2, sharex=ax1)
                ax2.plot(result_df['date'], result_df['TREND'], color='red', label='TREND')
                ax2.set_ylabel('TREND值')
                ax2.legend()
                ax2.grid(True)
                
                # 第三个子图：STATE
                ax3 = plt.subplot(3, 1, 3, sharex=ax1)
                ax3.plot(result_df['date'], result_df['STATE'], color='green', label='STATE')
                ax3.set_xlabel('日期')
                ax3.set_ylabel('STATE值')
                ax3.legend()
                ax3.grid(True)
                
                # 设置时间范围
                if start_date:
                    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
                    mask = result_df['date'] >= start_dt
                    if mask.any():
                        x_min = result_df.loc[mask, 'date'].min()
                        x_max = result_df['date'].max()
                        ax1.set_xlim(x_min, x_max)
                
                plt.tight_layout()
                
                # 保存趋势组合图
                trend_chart_file = os.path.join(calculator.output_dir, f"{index_code}_{index_name}_Trend_Analysis.png")
                plt.savefig(trend_chart_file, dpi=300)
                print(f"已保存趋势分析图表到: {trend_chart_file}")
                plt.close()
                
                # 绘制ADX均线分析图
                plt.figure(figsize=(14, 10))
                
                # 第一个子图：价格和MAADX
                ax1 = plt.subplot(3, 1, 1)
                ax1.plot(result_df['date'], result_df['close'], label='收盘价')
                ax1.plot(result_df['date'], result_df['MAADX'], label='MAADX', color='purple')
                ax1.set_title(f"{index_name} - ADX均线分析")
                ax1.set_ylabel('价格')
                ax1.legend()
                ax1.grid(True)
                
                # 第二个子图：ADX
                ax2 = plt.subplot(3, 1, 2, sharex=ax1)
                ax2.plot(result_df['date'], result_df['ADX'], color='orange', label='ADX')
                ax2.set_ylabel('ADX值')
                ax2.legend()
                ax2.grid(True)
                
                # 第三个子图：ADX均线距离
                ax3 = plt.subplot(3, 1, 3, sharex=ax1)
                ax3.plot(result_df['date'], result_df['MAADXSTATE'], color='blue', label='ADX均线距离')
                # 添加0轴线
                ax3.axhline(y=0, color='r', linestyle='-', alpha=0.3)
                ax3.set_xlabel('日期')
                ax3.set_ylabel('距离百分比')
                ax3.legend()
                ax3.grid(True)
                
                # 设置时间范围
                if start_date:
                    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
                    mask = result_df['date'] >= start_dt
                    if mask.any():
                        x_min = result_df.loc[mask, 'date'].min()
                        x_max = result_df['date'].max()
                        ax1.set_xlim(x_min, x_max)
                
                plt.tight_layout()
                
                # 保存ADX均线分析图
                maadx_chart_file = os.path.join(calculator.output_dir, f"{index_code}_{index_name}_MAADX_Analysis.png")
                plt.savefig(maadx_chart_file, dpi=300)
                print(f"已保存ADX均线分析图表到: {maadx_chart_file}")
                plt.close()
                
                # 绘制流动性中枢分析图
                plt.figure(figsize=(14, 10))
                
                # 第一个子图：价格走势
                ax1 = plt.subplot(3, 1, 1)
                ax1.plot(result_df['date'], result_df['close'], label='收盘价')
                ax1.set_title(f"{index_name} - 流动性中枢分析")
                ax1.set_ylabel('价格')
                ax1.legend()
                ax1.grid(True)
                
                # 第二个子图：成交额和均量
                ax2 = plt.subplot(3, 1, 2, sharex=ax1)
                ax2.plot(result_df['date'], result_df['amount'], color='blue', label='成交额', alpha=0.7)
                ax2.plot(result_df['date'], result_df['MA_AMOUNT_5'], color='orange', label='5日均量')
                ax2.plot(result_df['date'], result_df['MA_AMOUNT_20'], color='green', label='20日均量')
                
                # 标记放量和缩量点
                volume_up_indices = result_df[result_df['VOLUME_UP'] == 1].index
                volume_down_indices = result_df[result_df['VOLUME_DOWN'] == 1].index
                
                if not result_df.empty and 'date' in result_df.columns:
                    for idx in volume_up_indices:
                        if idx < len(result_df['date']):
                            ax2.scatter(result_df['date'].iloc[idx], result_df['amount'].iloc[idx], 
                                       color='red', marker='^', s=60, label='放量' if idx == volume_up_indices[0] else "")
                    
                    for idx in volume_down_indices:
                        if idx < len(result_df['date']):
                            ax2.scatter(result_df['date'].iloc[idx], result_df['amount'].iloc[idx], 
                                      color='purple', marker='v', s=60, label='缩量' if idx == volume_down_indices[0] else "")
                
                ax2.set_ylabel('成交额')
                handles, labels = ax2.get_legend_handles_labels()
                by_label = dict(zip(labels, handles))
                ax2.legend(by_label.values(), by_label.keys())
                ax2.grid(True)
                
                # 第三个子图：流动性得分
                ax3 = plt.subplot(3, 1, 3, sharex=ax1)
                ax3.plot(result_df['date'], result_df['LIQUIDITY_SCORE'], color='red', label='流动性得分')
                # 添加0轴线
                ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
                # 添加1和-1的辅助线
                ax3.axhline(y=1, color='green', linestyle='--', alpha=0.3)
                ax3.axhline(y=-1, color='red', linestyle='--', alpha=0.3)
                ax3.set_xlabel('日期')
                ax3.set_ylabel('得分')
                ax3.legend()
                ax3.grid(True)
                
                # 设置时间范围
                if start_date:
                    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
                    mask = result_df['date'] >= start_dt
                    if mask.any():
                        x_min = result_df.loc[mask, 'date'].min()
                        x_max = result_df['date'].max()
                        ax1.set_xlim(x_min, x_max)
                
                plt.tight_layout()
                
                # 保存流动性中枢分析图
                liquidity_chart_file = os.path.join(calculator.output_dir, f"{index_code}_{index_name}_Liquidity_Analysis.png")
                plt.savefig(liquidity_chart_file, dpi=300)
                print(f"已保存流动性中枢分析图表到: {liquidity_chart_file}")
                plt.close()
                
            except ValueError:
                print("输入的天数无效，将显示所有数据")
                # 绘制指标图表（显示所有数据）
                calculator.plot_indicator(result_df, "SMA20")
                calculator.plot_indicator(result_df, "ADX")
                calculator.plot_indicator(result_df, "STDBIAS")
                calculator.plot_indicator(result_df, "TREND")
                calculator.plot_indicator(result_df, "STATE")
                calculator.plot_indicator(result_df, "MAADXSTATE")
                calculator.plot_indicator(result_df, "LIQUIDITY_SCORE")
        
        print(f"\n{index_name}({index_code}) 的技术指标计算完成!")
        print(f"结果已保存到: {calculator.output_dir}/{index_code}_{index_name}_indicators.csv")
        
        # 显示趋势判断结果
        try:
            last_row = result_df.iloc[-1]
            print("\n最新趋势判断结果:")
            print(f"日期: {last_row['date'].strftime('%Y-%m-%d')}")
            print(f"收盘价: {last_row['close']}")
            print(f"ADX值: {last_row['ADX']:.2f}")
            print(f"趋势判断(TREND): {last_row['TREND']}")
            print(f"趋势状态(STATE): {last_row['STATE']}")
            print(f"ADX均线(MAADX): {last_row['MAADX']:.2f}")
            print(f"ADX均线距离(MAADXSTATE): {last_row['MAADXSTATE']:.2f}%")
            print(f"流动性得分(LIQUIDITY_SCORE): {last_row['LIQUIDITY_SCORE']:.2f}")
            
            # 趋势解释
            trend_value = last_row['TREND']
            state_value = last_row['STATE']
            maadx_state = last_row['MAADXSTATE']
            liquidity_score = last_row['LIQUIDITY_SCORE']
            
            if trend_value > 0:
                trend_msg = "上升趋势"
                if trend_value > 1:
                    trend_msg += "，趋势加速"
            else:
                trend_msg = "无明显趋势"
            
            if state_value > 0:
                if state_value == 1:
                    state_msg = "看涨信号 - 普通强度"
                else:
                    state_msg = "看涨信号 - 强烈信号"
            elif state_value < 0:
                if state_value == -1:
                    state_msg = "看跌信号 - 普通强度"
                else:
                    state_msg = "看跌信号 - 强烈信号"
            else:
                state_msg = "无明显信号"
            
            # ADX均线距离解释
            if maadx_state > 0:
                maadx_msg = f"价格高于ADX均线 {abs(maadx_state):.2f}%，可能存在超买风险"
                if maadx_state > 5:
                    maadx_msg += "，超买情况较为严重"
            elif maadx_state < 0:
                maadx_msg = f"价格低于ADX均线 {abs(maadx_state):.2f}%，可能存在超卖机会"
                if maadx_state < -5:
                    maadx_msg += "，超卖情况较为严重"
            else:
                maadx_msg = "价格处于ADX均线位置，处于中性状态"
            
            # 流动性中枢解释
            if liquidity_score > 1:
                liquidity_msg = "市场流动性强，成交活跃度高"
            elif liquidity_score > 0:
                liquidity_msg = "市场流动性略好，成交趋于活跃"
            elif liquidity_score < -1:
                liquidity_msg = "市场流动性较弱，成交明显萎缩"
            elif liquidity_score < 0:
                liquidity_msg = "市场流动性略差，成交趋于萎缩"
            else:
                liquidity_msg = "市场流动性中性"
                
            # 检查是否有放量或缩量信号
            volume_signals = False
            if 'VOLUME_UP' in result_df.columns and last_row['VOLUME_UP'] == 1:
                liquidity_msg += "，今日放量明显，关注后续走势"
                volume_signals = True
            elif 'VOLUME_DOWN' in result_df.columns and last_row['VOLUME_DOWN'] == 1:
                liquidity_msg += "，今日缩量明显，可能是阶段性信号"
                volume_signals = True
            
            print(f"趋势分析: {trend_msg}")
            print(f"信号分析: {state_msg}")
            print(f"ADX均线分析: {maadx_msg}")
            print(f"流动性分析: {liquidity_msg}")
            
            # 周期Y的分析
            adx_value = last_row['ADX']
            # 计算Y值
            y_value = 5 if round(adx_value - 1) >= 45 else 50 - min(round(adx_value - 1), 50)
            print(f"当前ADX均线周期(Y): {int(y_value)}")
            
            # 提供综合判断
            print("\n综合分析:")
            
            # 综合趋势和流动性
            if trend_value > 0 and liquidity_score > 0:
                print("趋势向上且流动性良好，市场环境积极")
            elif trend_value > 0 and liquidity_score < 0:
                print("趋势向上但流动性不足，上涨动能可能不足")
            elif trend_value == 0 and liquidity_score > 0:
                print("趋势尚不明确但流动性改善，可能酝酿新趋势")
            elif trend_value == 0 and liquidity_score < -1:
                print("无明显趋势且流动性显著萎缩，市场不活跃")
            
            # 综合ADX均线和流动性
            if maadx_state < -3 and liquidity_score > 0:
                print("价格低于ADX均线且流动性转好，可能出现反弹机会")
            elif maadx_state > 3 and liquidity_score < 0:
                print("价格高于ADX均线且流动性转弱，注意可能回调")
            
            # 综合所有因素
            if trend_value > 0 and maadx_state < 0 and liquidity_score > 0:
                print("趋势向上、价格低于ADX均线、流动性良好，可能是较好的买入时机")
            elif trend_value == 0 and abs(maadx_state) < 2 and abs(liquidity_score) < 1:
                print("趋势不明、价格接近ADX均线、流动性中性，建议观望")
            
        except Exception as e:
            print(f"显示趋势判断结果时出错: {e}")

if __name__ == "__main__":
    main() 