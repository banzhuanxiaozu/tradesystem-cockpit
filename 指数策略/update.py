import os
import sys
import time
import subprocess
from datetime import datetime

def run_script(script_name):
    """运行指定的Python脚本"""
    print(f"\n{'='*50}")
    print(f"开始执行脚本: {script_name}")
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*50}\n")
    
    # 构建脚本路径
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    script_path = os.path.abspath(script_path)  # 获取绝对路径
    
    # 使用subprocess替代os.system，更好地处理中文路径
    try:
        result = subprocess.run([sys.executable, script_path], 
                              capture_output=False, 
                              text=True,
                              cwd=os.path.dirname(__file__))
        result_code = result.returncode
    except Exception as e:
        print(f"执行脚本时发生错误: {e}")
        result_code = 1
    
    if result_code == 0:
        print(f"\n{'='*50}")
        print(f"脚本 {script_name} 执行完成")
        print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*50}\n")
        return True
    else:
        print(f"\n{'='*50}")
        print(f"脚本 {script_name} 执行失败，错误代码: {result_code}")
        print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*50}\n")
        return False

if __name__ == "__main__":
    start_time = time.time()
    print(f"开始执行更新流程，当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 第一步：更新中证指数数据
    update_data_success = run_script("update_csi_data.py")
    
    # 第二步：处理所有指数指标
    if update_data_success:
        process_success = run_script("process_all_indices.py")
    else:
        print("由于数据更新失败，跳过指标处理步骤")
        process_success = False

    # 第三步：计算市场风格
    if update_data_success and process_success:
        market_style_success = run_script("calculate_market_style.py")
    else:
        print("由于前序步骤失败，跳过市场风格计算步骤")
        market_style_success = False

    # 第四步：生成周线和月线数据
    if update_data_success:
        weekly_monthly_success = run_script("process_index_weekly_monthly.py")
    else:
        print("由于数据更新失败，跳过周线/月线数据生成步骤")
        weekly_monthly_success = False

    # 第五步：计算周线和月线指标
    if weekly_monthly_success:
        print("\n开始计算周线和月线技术指标...")
        weekly_ind_success = run_script("update_index_weekly_indicators.py")
        monthly_ind_success = run_script("update_index_monthly_indicators.py")
        indicators_success = weekly_ind_success and monthly_ind_success
    else:
        print("由于周线/月线数据生成失败，跳过指标计算步骤")
        indicators_success = False

    # 计算总耗时
    total_time = time.time() - start_time
    minutes, seconds = divmod(total_time, 60)
    hours, minutes = divmod(minutes, 60)
    
    print(f"\n{'='*50}")
    print(f"全部更新流程执行完成")
    print(f"开始时间: {datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总耗时: {int(hours)}小时 {int(minutes)}分钟 {seconds:.1f}秒")
    
    # 生成详细的执行状态报告
    print("执行状态详情:")
    print(f"  第一步 - 数据更新: {'成功' if update_data_success else '失败'}")
    print(f"  第二步 - 指标处理: {'成功' if process_success else '失败'}")
    print(f"  第三步 - 市场风格: {'成功' if market_style_success else '失败'}")
    print(f"  第四步 - 周/月线数据: {'成功' if weekly_monthly_success else '失败'}")
    print(f"  第五步 - 周/月线指标: {'成功' if indicators_success else '失败'}")
    print()

    if update_data_success and process_success and market_style_success and weekly_monthly_success and indicators_success:
        print("更新状态: 全部成功")
    elif update_data_success:
        print("更新状态: 部分步骤成功")
    else:
        print("更新状态: 存在失败步骤")
    
    print(f"{'='*50}")
    
    # 更新数据湖（扩展）
    print("\n=== 开始更新统一数据湖 ===")
    try:
        import subprocess
        import sys
        cockpit_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        scripts = [
            "cockpit_core/pipeline/migrate_csv_to_parquet.py",
            "cockpit_core/pipeline/scan_index_signals.py",
            "cockpit_core/pipeline/export_index_rotation.py",
            "cockpit_core/pipeline/scan_stock_signals.py",
            "cockpit_core/web/generate_dashboard.py",
        ]
        for script in scripts:
            script_path = os.path.join(cockpit_dir, script)
            print(f"执行: {script}")
            result = subprocess.run([sys.executable, script_path], capture_output=True, text=True, cwd=cockpit_dir)
            if result.returncode != 0:
                print(f"[warn] {script} 异常: {result.stderr[:200]}")
            else:
                print(f"[ok] {script} 完成")
        print("=== 数据湖更新完成 ===")
    except Exception as e:
        print(f"[warn] 数据湖更新异常: {e}")
