#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速更新行业排名脚本
针对常见使用场景的快捷脚本

使用场景：
1. 只更新最近7天数据（推荐）
2. 只更新最近30天数据
3. 从断点继续更新
4. 完全重新计算（小批量）
"""

import os
import sys
from datetime import datetime, timedelta

# 添加路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from update_industry_holding_rank_batch import BatchIndustryRankUpdater

def show_menu():
    """显示选择菜单"""
    print("\n" + "="*60)
    print("🚀 行业排名快速更新工具")
    print("="*60)
    print("请选择更新模式:")
    print("1. 📅 更新最近7天数据 (推荐，快速)")
    print("2. 📅 更新最近30天数据")
    print("3. 🔄 从断点继续更新 (恢复中断的任务)")
    print("4. 🎯 更新最近1天数据 (今日)")
    print("5. ⚙️  自定义日期范围")
    print("6. 🔧 完全重新计算 (所有数据，耗时长)")
    print("7. ❌ 退出")
    print("="*60)

def main():
    while True:
        show_menu()
        choice = input("请输入选择 (1-7): ").strip()
        
        if choice == '1':
            # 最近7天
            print("\n🚀 开始更新最近7天的行业排名数据...")
            updater = BatchIndustryRankUpdater(batch_size=7)
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
            
            success = updater.update_industry_holding_rank(
                start_date=start_date,
                end_date=end_date,
                resume=False
            )
            
            if success:
                print("✅ 最近7天数据更新完成!")
            else:
                print("❌ 更新失败!")
            break
            
        elif choice == '2':
            # 最近30天
            print("\n🚀 开始更新最近30天的行业排名数据...")
            updater = BatchIndustryRankUpdater(batch_size=15)
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
            
            success = updater.update_industry_holding_rank(
                start_date=start_date,
                end_date=end_date,
                resume=False
            )
            
            if success:
                print("✅ 最近30天数据更新完成!")
            else:
                print("❌ 更新失败!")
            break
            
        elif choice == '3':
            # 断点续传
            print("\n🔄 从断点继续更新...")
            updater = BatchIndustryRankUpdater(batch_size=20)
            
            success = updater.update_industry_holding_rank(resume=True)
            
            if success:
                print("✅ 断点续传完成!")
            else:
                print("❌ 更新失败!")
            break
            
        elif choice == '4':
            # 今日数据
            print("\n🚀 开始更新今日数据...")
            updater = BatchIndustryRankUpdater(batch_size=1)
            today = datetime.now().strftime('%Y-%m-%d')
            
            success = updater.update_industry_holding_rank(
                start_date=today,
                end_date=today,
                resume=False
            )
            
            if success:
                print("✅ 今日数据更新完成!")
            else:
                print("❌ 更新失败!")
            break
            
        elif choice == '5':
            # 自定义日期
            print("\n⚙️  自定义日期范围")
            start_date = input("请输入开始日期 (YYYY-MM-DD): ").strip()
            end_date = input("请输入结束日期 (YYYY-MM-DD): ").strip()
            batch_size = input("请输入批处理大小 (天数，默认20): ").strip()
            
            if not batch_size:
                batch_size = 20
            else:
                batch_size = int(batch_size)
            
            print(f"\n🚀 开始更新 {start_date} 到 {end_date} 的数据...")
            updater = BatchIndustryRankUpdater(batch_size=batch_size)
            
            success = updater.update_industry_holding_rank(
                start_date=start_date,
                end_date=end_date,
                resume=False
            )
            
            if success:
                print("✅ 自定义范围更新完成!")
            else:
                print("❌ 更新失败!")
            break
            
        elif choice == '6':
            # 完全重新计算
            print("\n⚠️  警告: 完全重新计算将处理所有历史数据，可能需要数小时!")
            confirm = input("确定要继续吗? (y/N): ").strip().lower()
            
            if confirm in ['y', 'yes']:
                print("\n🚀 开始完全重新计算...")
                updater = BatchIndustryRankUpdater(batch_size=10)  # 小批量处理
                
                success = updater.update_industry_holding_rank(resume=False)
                
                if success:
                    print("✅ 完全重新计算完成!")
                else:
                    print("❌ 更新失败!")
            else:
                print("取消操作")
            break
            
        elif choice == '7':
            print("退出程序")
            break
            
        else:
            print("❌ 无效选择，请输入 1-7")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n程序出错: {e}")
        import traceback
        traceback.print_exc()