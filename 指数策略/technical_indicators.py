import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime
import logging

from index_path_utils import resolve_data_dir

# 配置日志 - 优化输出，减少冗余信息
logging.basicConfig(
    level=logging.WARNING,  # 提高日志级别，减少输出
    format='%(levelname)s - %(message)s',  # 简化格式
    handlers=[
        logging.FileHandler('technical_indicators.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
# 避免重复添加处理器
if len(logger.handlers) > 0:
    # 如果已经有处理器，清除basicConfig添加的默认处理器
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    # 重新添加处理器
    file_handler = logging.FileHandler('technical_indicators.log')
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

class TechnicalIndicatorCalculator:
    """技术指标计算器类，用于计算各种技术指标"""
    
    def __init__(self, data_dir="csi_data"):
        """
        初始化技术指标计算器
        
        参数:
            data_dir: 存储原始数据的目录
        """
        self.data_dir = resolve_data_dir(data_dir)
        self.output_dir = "indicator_results"
        # 创建输出目录
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
        # 创建存储所有指标的字典
        self.indicators = {}
        
    def register_indicator(self, name, function):
        """
        注册新的技术指标
        
        参数:
            name: 指标名称
            function: 计算指标的函数，该函数应接受一个DataFrame并返回包含指标值的Series或DataFrame
        """
        self.indicators[name] = function
        
    def load_index_data(self, index_code=None, index_name=None, use_combined=False):
        """
        加载指数数据
        
        参数:
            index_code: 指数代码，如果为None则使用combined文件
            index_name: 指数名称，用于构建文件名
            use_combined: 是否使用合并后的所有指数数据文件
            
        返回:
            DataFrame: 包含指数数据的DataFrame
        """
        try:
            if use_combined:
                # 加载合并的数据文件
                file_path = os.path.join(self.data_dir, "all_csi_indices_data.csv")
                # 减少加载文件的日志输出
                pass
                df = pd.read_csv(file_path)
                
                # 如果指定了指数代码，则筛选该指数的数据
                if index_code:
                    df = df[df['指数代码'] == index_code]
                    
                if df.empty:
                    logger.warning(f"未找到指数代码为 {index_code} 的数据")
                    return pd.DataFrame()
                    
            elif index_code and index_name:
                # 加载单个指数的数据文件
                file_path = os.path.join(self.data_dir, f"{index_code}-{index_name}.csv")
                # 减少加载文件的日志输出
                pass
                
                if not os.path.exists(file_path):
                    logger.warning(f"文件不存在: {file_path}")
                    return pd.DataFrame()
                    
                df = pd.read_csv(file_path)
                
            else:
                # 如果没有提供足够的信息
                logger.error("请提供指数代码和名称，或使用合并数据文件")
                return pd.DataFrame()
            
            # 确保日期列是datetime格式
            df['date'] = pd.to_datetime(df['date'])
            
            # 按日期排序
            df = df.sort_values('date')
            
            return df
            
        except Exception as e:
            logger.error(f"加载数据时出错: {e}")
            return pd.DataFrame()
            
    def calculate_indicators(self, df, indicators=None):
        """
        计算指标
        
        参数:
            df: 包含价格数据的DataFrame
            indicators: 要计算的指标名称列表，如果为None则计算所有注册的指标
            
        返回:
            DataFrame: 包含原始数据和计算的指标的DataFrame
        """
        if df.empty:
            logger.warning("输入数据为空，无法计算指标")
            return df
            
        # 创建结果DataFrame的副本
        result_df = df.copy()
        
        # 如果未指定指标，则使用所有注册的指标
        if indicators is None:
            indicators = list(self.indicators.keys())
            
        # 计算每个指标
        for indicator_name in indicators:
            if indicator_name in self.indicators:
                try:
                    # 减少指标计算的日志输出
                    pass
                    # 调用指标计算函数
                    indicator_result = self.indicators[indicator_name](df)
                    
                    # 如果结果是Series，直接添加到结果DataFrame
                    if isinstance(indicator_result, pd.Series):
                        result_df[indicator_name] = indicator_result
                    # 如果结果是DataFrame，将每列添加到结果DataFrame
                    elif isinstance(indicator_result, pd.DataFrame):
                        for col in indicator_result.columns:
                            result_df[f"{indicator_name}_{col}"] = indicator_result[col]
                    else:
                        logger.warning(f"指标 {indicator_name} 返回了不支持的数据类型")
                        
                except Exception as e:
                    logger.error(f"计算指标 {indicator_name} 时出错: {e}")
            else:
                logger.warning(f"未注册的指标: {indicator_name}")
                
        return result_df
        
    def save_results(self, df, output_file=None, index_code=None, index_name=None):
        """
        保存计算结果
        
        参数:
            df: 包含指标结果的DataFrame
            output_file: 输出文件名，如果为None则自动生成
            index_code: 指数代码
            index_name: 指数名称
        """
        if df.empty:
            logger.warning("结果数据为空，不保存")
            return
            
        try:
            # 如果未指定输出文件名，则自动生成
            if output_file is None:
                if index_code and index_name:
                    output_file = f"{index_code}_{index_name}_indicators.csv"
                else:
                    output_file = f"indicators_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    
            # 构建完整的输出路径
            output_path = os.path.join(self.output_dir, output_file)
            
            # 保存结果
            df.to_csv(output_path, index=False, encoding='utf-8-sig')
            # 减少保存文件的日志输出
            pass
            
        except Exception as e:
            logger.error(f"保存结果时出错: {e}")
            
    def process_all_indices(self, indicators=None):
        """
        处理所有指数数据，计算指标并保存结果
        
        参数:
            indicators: 要计算的指标名称列表，如果为None则计算所有注册的指标
        """
        # 获取数据目录中的所有CSV文件
        try:
            files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv') and f != 'all_csi_indices_data.csv']
            
            if not files:
                logger.warning(f"在 {self.data_dir} 目录下未找到CSV文件")
                return
                
            # 只在文件数量少时显示
            if len(files) <= 10:
                print(f"[INFO] 找到 {len(files)} 个指数数据文件")
            
            # 处理每个文件
            for file in files:
                try:
                    # 从文件名解析指数代码和名称
                    parts = file.split('_')
                    if len(parts) >= 2:
                        index_code = parts[0]
                        index_name = '_'.join(parts[1:]).replace('.csv', '')
                        
                        # 减少单个指数处理的日志输出
                        pass
                        
                        # 加载数据
                        df = self.load_index_data(index_code, index_name)
                        
                        if not df.empty:
                            # 计算指标
                            result_df = self.calculate_indicators(df, indicators)
                            
                            # 保存结果
                            self.save_results(result_df, index_code=index_code, index_name=index_name)
                    else:
                        logger.warning(f"无法从文件名 {file} 解析指数信息")
                        
                except Exception as e:
                    logger.error(f"处理文件 {file} 时出错: {e}")
                    
        except Exception as e:
            logger.error(f"处理所有指数时出错: {e}")
            
    def plot_indicator(self, df, indicator_name, price_col='close', date_col='date', 
                      start_date=None, end_date=None, figsize=(12, 6)):
        """
        绘制指标图表
        
        参数:
            df: 包含指标数据的DataFrame
            indicator_name: 指标名称（列名）
            price_col: 价格列名
            date_col: 日期列名
            start_date: 开始日期
            end_date: 结束日期
            figsize: 图表大小
        """
        if df.empty or indicator_name not in df.columns:
            logger.warning(f"数据为空或不包含指标 {indicator_name}")
            return
            
        try:
            # 筛选日期范围
            plot_df = df.copy()
            if date_col in plot_df.columns:
                plot_df[date_col] = pd.to_datetime(plot_df[date_col])
                
                if start_date:
                    start_date = pd.to_datetime(start_date)
                    plot_df = plot_df[plot_df[date_col] >= start_date]
                    
                if end_date:
                    end_date = pd.to_datetime(end_date)
                    plot_df = plot_df[plot_df[date_col] <= end_date]
            
            # 创建两个子图
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True, 
                                          gridspec_kw={'height_ratios': [2, 1]})
            
            # 绘制价格图
            ax1.plot(plot_df[date_col], plot_df[price_col], label=price_col)
            ax1.set_title(f"价格走势和{indicator_name}指标")
            ax1.set_ylabel("价格")
            ax1.legend()
            ax1.grid(True)
            
            # 绘制指标图
            ax2.plot(plot_df[date_col], plot_df[indicator_name], color='orange', label=indicator_name)
            ax2.set_xlabel("日期")
            ax2.set_ylabel(indicator_name)
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            
            # 保存图表
            index_info = ""
            if '指数代码' in df.columns and '指数名称' in df.columns:
                index_code = df['指数代码'].iloc[0]
                index_name = df['指数名称'].iloc[0]
                index_info = f"{index_code}_{index_name}_"
                
            output_file = os.path.join(self.output_dir, f"{index_info}{indicator_name}_chart.png")
            plt.savefig(output_file, dpi=300)
            # 减少图表保存的日志输出
            pass
            
            # 显示图表
            plt.show()
            
        except Exception as e:
            logger.error(f"绘制图表时出错: {e}")

# 示例：如何使用这个框架
def example_usage():
    # 创建计算器实例
    calculator = TechnicalIndicatorCalculator()
    
    # 定义一个简单的移动平均线指标函数
    def sma(df, window=20, price_col='close'):
        """计算简单移动平均线"""
        return df[price_col].rolling(window=window).mean()
    
    # 注册指标
    calculator.register_indicator("SMA20", lambda df: sma(df, window=20))
    calculator.register_indicator("SMA50", lambda df: sma(df, window=50))
    
    # 加载单个指数数据
    df = calculator.load_index_data(index_code="399001", index_name="深证成指")
    
    # 计算指标
    result_df = calculator.calculate_indicators(df)
    
    # 保存结果
    calculator.save_results(result_df)
    
    # 绘制图表
    calculator.plot_indicator(result_df, "SMA20")
    
    # 处理所有指数
    # calculator.process_all_indices()

if __name__ == "__main__":
    # 示例用法
    # example_usage()
    
    # 创建计算器实例
    calculator = TechnicalIndicatorCalculator()
    
    # 这里可以添加您自定义的技术指标
    
    # 处理单个指数或所有指数
    # calculator.process_all_indices() 
