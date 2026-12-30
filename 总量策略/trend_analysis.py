import os
import pandas as pd
import matplotlib.pyplot as plt
from font_config import ensure_chinese_font

# 设置中文显示
ensure_chinese_font()

def analyze_trend_statistics(data_dir):
    """分析每日趋势股票的数量和成交额统计"""
    print("开始分析趋势统计...")
    
    # 获取所有日线数据文件
    daily_files = [f for f in os.listdir(data_dir) if f.endswith('_daily.pkl')]
    print(f"发现 {len(daily_files)} 个股票数据文件")
    
    # 用于存储每日统计数据
    daily_stats = {
        'up_count': {},    # 上涨趋势股票数
        'down_count': {},  # 下跌趋势股票数
        'up_amount': {},   # 上涨趋势股票成交额
        'down_amount': {}  # 下跌趋势股票成交额
    }
    
    # 遍历所有股票数据
    for idx, file in enumerate(daily_files, 1):
        stock_code = file.replace('_daily.pkl', '')
        file_path = os.path.join(data_dir, file)
        
        if idx % 100 == 0:
            print(f"正在处理第 {idx}/{len(daily_files)} 个文件...")
        
        try:
            data = pd.read_pickle(file_path)
            if 'BASICTREND' not in data.columns or '成交额' not in data.columns:
                continue
                
            # 遍历每一天的数据
            for date, row in data.iterrows():
                date = pd.to_datetime(date).strftime('%Y-%m-%d')
                
                # 初始化当天的计数器
                if date not in daily_stats['up_count']:
                    daily_stats['up_count'][date] = 0
                    daily_stats['down_count'][date] = 0
                    daily_stats['up_amount'][date] = 0
                    daily_stats['down_amount'][date] = 0
                
                # 统计趋势和成交额
                if row['BASICTREND'] > 0:
                    daily_stats['up_count'][date] += 1
                    daily_stats['up_amount'][date] += row['成交额']
                elif row['BASICTREND'] < 0:
                    daily_stats['down_count'][date] += 1
                    daily_stats['down_amount'][date] += row['成交额']
                    
        except Exception as e:
            print(f"处理股票 {stock_code} 时出错: {e}")
    
    print("数据处理完成，开始生成统计图表...")
    
    # 转换为DataFrame
    dates = sorted(daily_stats['up_count'].keys())
    trend_df = pd.DataFrame({
        '上涨股票数': [daily_stats['up_count'][d] for d in dates],
        '下跌股票数': [daily_stats['down_count'][d] for d in dates],
        '上涨成交额': [daily_stats['up_amount'][d] / 100000000 for d in dates],  # 转换为亿元
        '下跌成交额': [daily_stats['down_amount'][d] / 100000000 for d in dates]  # 转换为亿元
    }, index=dates)
    
    # 保存为Excel文件
    excel_path = 'trend_statistics.xlsx'
    trend_df.to_excel(excel_path)
    print(f"\n统计数据已保存到: {excel_path}")
    
    # 创建一个包含两个子图的图表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
    
    # 绘制趋势股票数量图
    ax1.plot(trend_df.index, trend_df['上涨股票数'], label='上涨股票数', color='red')
    ax1.plot(trend_df.index, trend_df['下跌股票数'], label='下跌股票数', color='green')
    ax1.set_title('每日趋势股票数量统计')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('股票数量')
    ax1.tick_params(axis='x', rotation=45)
    ax1.legend()
    ax1.grid(True)
    
    # 绘制趋势股票成交额图
    ax2.plot(trend_df.index, trend_df['上涨成交额'], label='上涨股票成交额(亿元)', color='red')
    ax2.plot(trend_df.index, trend_df['下跌成交额'], label='下跌股票成交额(亿元)', color='green')
    ax2.set_title('每日趋势股票成交额统计')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('成交额(亿元)')
    ax2.tick_params(axis='x', rotation=45)
    ax2.legend()
    ax2.grid(True)
    
    # 调整子图之间的间距
    plt.tight_layout()
    
    # 显示图表
    plt.show()
    
    # 打印最近的统计数据
    print("\n最近5天的统计数据:")
    print(trend_df.tail())
    
    return trend_df

if __name__ == "__main__":
    # 设置数据目录路径
    data_dir = "data/processed"  # 根据实际情况修改路径
    
    # 检查目录是否存在
    if not os.path.exists(data_dir):
        print(f"错误：目录 {data_dir} 不存在！")
    else:
        # 运行分析
        trend_df = analyze_trend_statistics(data_dir) 
