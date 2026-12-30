#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
市场风格计算脚本
计算大盘成长/大盘价值、小盘成长/大盘成长、小盘成长/大盘价值三个关键比值
生成市场风格轮动分析数据
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import traceback


class MarketStyleCalculator:
    """市场风格计算器"""

    def __init__(self):
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.csi_data_dir = os.path.join(self.script_dir, "csi_data")
        self.output_dir = os.path.join(self.script_dir, "market_style_results")

        # 关键指数代码和名称
        self.style_indices = {
            '399372': '大盘成长',
            '399373': '大盘价值',
            '399376': '小盘成长',
            '399377': '小盘价值'
        }

        self.index_data = {}

    def load_index_data(self, index_code):
        """加载单个指数数据"""
        try:
            index_name = self.style_indices[index_code]
            file_path = os.path.join(self.csi_data_dir, f"{index_code}-{index_name}.csv")

            if not os.path.exists(file_path):
                print(f"[ERROR] 找不到文件: {file_path}")
                return None

            # 尝试不同编码读取CSV文件
            for encoding in ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                print(f"[ERROR] 无法读取文件: {file_path}")
                return None

            # 数据清理和格式化
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            df['close'] = pd.to_numeric(df['close'], errors='coerce')

            # 移除缺失数据
            df = df.dropna(subset=['close'])

            print(f"[OK] 成功加载 {index_name} 数据，共{len(df)}条记录")
            return df[['date', 'close']].copy()

        except Exception as e:
            print(f"[ERROR] 加载{index_code}数据时出错: {e}")
            return None

    def load_all_data(self):
        """加载所有风格指数数据"""
        print("开始加载市场风格指数数据...")

        for index_code in self.style_indices.keys():
            df = self.load_index_data(index_code)
            if df is not None:
                self.index_data[index_code] = df
            else:
                print(f"[ERROR] 无法加载指数 {index_code}")
                return False

        print(f"[OK] 成功加载所有 {len(self.index_data)} 个风格指数数据")
        return True

    def calculate_ratios(self):
        """计算市场风格比值"""
        try:
            print("开始计算市场风格比值...")

            # 获取所有数据共同的日期范围
            date_sets = []
            for code, df in self.index_data.items():
                date_sets.append(set(df['date']))

            # 找到共同日期
            common_dates = date_sets[0]
            for date_set in date_sets[1:]:
                common_dates = common_dates.intersection(date_set)

            common_dates = sorted(list(common_dates))

            print(f"[INFO] 共同日期范围: {len(common_dates)}天 ({min(common_dates)} 至 {max(common_dates)})")

            # 准备数据
            results = []

            for date in common_dates:
                try:
                    # 获取各指数在该日期的收盘价
                    prices = {}
                    for code, df in self.index_data.items():
                        price_row = df[df['date'] == date]
                        if not price_row.empty:
                            prices[code] = price_row['close'].iloc[0]
                        else:
                            prices[code] = None

                    # 检查是否所有价格都存在
                    if any(price is None for price in prices.values()):
                        continue

                    # 计算三个关键比值
                    large_cap_growth = prices['399372']  # 大盘成长
                    large_cap_value = prices['399373']   # 大盘价值
                    small_cap_growth = prices['399376']  # 小盘成长

                    # 避免除零错误
                    if large_cap_value == 0 or large_cap_growth == 0:
                        continue

                    ratio_1 = large_cap_growth / large_cap_value    # 大盘成长/大盘价值
                    ratio_2 = small_cap_growth / large_cap_growth   # 小盘成长/大盘成长
                    ratio_3 = small_cap_growth / large_cap_value    # 小盘成长/大盘价值

                    results.append({
                        'date': date,
                        'large_cap_growth_price': large_cap_growth,
                        'large_cap_value_price': large_cap_value,
                        'small_cap_growth_price': small_cap_growth,
                        'growth_value_ratio': ratio_1,        # 大盘成长/大盘价值
                        'small_large_growth_ratio': ratio_2,  # 小盘成长/大盘成长
                        'small_growth_large_value_ratio': ratio_3  # 小盘成长/大盘价值
                    })

                except Exception as e:
                    print(f"[WARNING] 处理日期 {date} 时出错: {e}")
                    continue

            if not results:
                print("[ERROR] 没有计算出任何比值数据")
                return None

            df_ratios = pd.DataFrame(results)
            df_ratios = df_ratios.sort_values('date')

            print(f"[OK] 成功计算 {len(df_ratios)} 天的市场风格比值数据")
            return df_ratios

        except Exception as e:
            print(f"[ERROR] 计算比值时出错: {e}")
            traceback.print_exc()
            return None

    def add_technical_indicators(self, df):
        """添加技术指标"""
        try:
            print("计算技术指标...")

            # 为每个比值添加移动平均线
            ratio_columns = ['growth_value_ratio', 'small_large_growth_ratio', 'small_growth_large_value_ratio']

            for col in ratio_columns:
                # 5日移动平均
                df[f'{col}_ma5'] = df[col].rolling(window=5).mean()
                # 20日移动平均
                df[f'{col}_ma20'] = df[col].rolling(window=20).mean()
                # 60日移动平均
                df[f'{col}_ma60'] = df[col].rolling(window=60).mean()

                # 计算相对强弱指标（简化版）
                df[f'{col}_rsi'] = self.calculate_rsi(df[col])

                # 计算偏离度（当前值相对20日均线的偏离）
                df[f'{col}_deviation'] = ((df[col] - df[f'{col}_ma20']) / df[f'{col}_ma20'] * 100).round(2)

            print("[OK] 技术指标计算完成")
            return df

        except Exception as e:
            print(f"[ERROR] 计算技术指标时出错: {e}")
            return df

    def calculate_rsi(self, prices, period=14):
        """计算RSI指标"""
        try:
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            return rsi.round(2)
        except:
            return pd.Series([np.nan] * len(prices))

    def save_results(self, df_ratios, df_analysis):
        """保存计算结果"""
        try:
            print("保存计算结果...")

            # 保存基础比值数据
            ratios_file = os.path.join(self.output_dir, "market_style_ratios.csv")
            df_ratios.to_csv(ratios_file, index=False, encoding='utf-8-sig')
            print(f"[OK] 基础比值数据已保存至: {ratios_file}")

            # 保存包含技术指标的分析数据
            analysis_file = os.path.join(self.output_dir, "market_style_analysis.csv")
            df_analysis.to_csv(analysis_file, index=False, encoding='utf-8-sig')
            print(f"[OK] 技术分析数据已保存至: {analysis_file}")

            # 生成简要统计报告
            self.generate_summary_report(df_analysis)

            return True

        except Exception as e:
            print(f"[ERROR] 保存结果时出错: {e}")
            return False

    def generate_summary_report(self, df):
        """生成简要统计报告"""
        try:
            print("\n" + "="*50)
            print("市场风格分析报告")
            print("="*50)

            if df.empty:
                print("[INFO] 数据为空，无法生成报告")
                return

            latest_data = df.iloc[-1]
            print(f"数据日期范围: {df['date'].min()} 至 {df['date'].max()}")
            print(f"总计数据量: {len(df)} 天")
            print(f"最新数据日期: {latest_data['date']}")
            print()

            print("最新市场风格比值:")
            print(f"大盘成长/大盘价值: {latest_data['growth_value_ratio']:.4f}")
            print(f"小盘成长/大盘成长: {latest_data['small_large_growth_ratio']:.4f}")
            print(f"小盘成长/大盘价值: {latest_data['small_growth_large_value_ratio']:.4f}")
            print()

            # 计算各比值的统计信息
            ratios = ['growth_value_ratio', 'small_large_growth_ratio', 'small_growth_large_value_ratio']
            ratio_names = ['大盘成长/大盘价值', '小盘成长/大盘成长', '小盘成长/大盘价值']

            print("历史统计信息:")
            for ratio, name in zip(ratios, ratio_names):
                mean_val = df[ratio].mean()
                std_val = df[ratio].std()
                current_val = latest_data[ratio]
                z_score = (current_val - mean_val) / std_val if std_val != 0 else 0

                print(f"{name}:")
                print(f"  当前值: {current_val:.4f}")
                print(f"  历史均值: {mean_val:.4f}")
                print(f"  标准差: {std_val:.4f}")
                print(f"  Z-Score: {z_score:.2f}")

                if z_score > 1.5:
                    print(f"  [INFO] 当前处于历史高位")
                elif z_score < -1.5:
                    print(f"  [INFO] 当前处于历史低位")
                else:
                    print(f"  [INFO] 当前处于正常区间")
                print()

            print("="*50)

        except Exception as e:
            print(f"[ERROR] 生成报告时出错: {e}")

    def run(self):
        """执行完整的市场风格计算流程"""
        try:
            print("开始执行市场风格计算...")
            print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print()

            # 1. 加载数据
            if not self.load_all_data():
                print("[ERROR] 数据加载失败")
                return False

            # 2. 计算比值
            df_ratios = self.calculate_ratios()
            if df_ratios is None:
                print("[ERROR] 比值计算失败")
                return False

            # 3. 添加技术指标
            df_analysis = self.add_technical_indicators(df_ratios.copy())

            # 4. 保存结果
            if not self.save_results(df_ratios, df_analysis):
                print("[ERROR] 结果保存失败")
                return False

            print(f"\n[OK] 市场风格计算完成！")
            print(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            return True

        except Exception as e:
            print(f"[ERROR] 执行过程中出错: {e}")
            traceback.print_exc()
            return False


if __name__ == "__main__":
    calculator = MarketStyleCalculator()
    success = calculator.run()

    if success:
        sys.exit(0)
    else:
        sys.exit(1)