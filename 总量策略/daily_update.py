import os
import sys
import subprocess
import time
import logging
from datetime import datetime

# 获取项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

# 导入配置
from config.config import Config

def setup_logger():
    """配置日志"""
    log_dir = os.path.join(BASE_DIR, 'logs')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    log_file = os.path.join(log_dir, f'daily_update_{datetime.now().strftime("%Y%m%d")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def run_script(script_name, logger, config=None):
    """运行指定的脚本并记录结果"""
    logger.info(f"开始运行 {script_name}...")
    start_time = time.time()
    
    try:
        # 准备环境变量，确保脚本可以找到正确的数据路径
        env = os.environ.copy()
        if config:
            env['DATA_PATH'] = config.DATA_PATH
        
        # 使用subprocess运行脚本，但不捕获输出，让输出直接显示在控制台
        result = subprocess.run(
            [sys.executable, os.path.join(BASE_DIR, script_name)],
            check=True,
            env=env
        )
        
        end_time = time.time()
        logger.info(f"{script_name} 运行完成，耗时: {end_time - start_time:.2f}秒")
        return True
    
    except subprocess.CalledProcessError as e:
        end_time = time.time()
        logger.error(f"{script_name} 运行失败，退出码: {e.returncode}，耗时: {end_time - start_time:.2f}秒")
        return False
    
    except Exception as e:
        end_time = time.time()
        logger.error(f"{script_name} 运行出错: {e}，耗时: {end_time - start_time:.2f}秒")
        return False

def daily_update():
    """执行每日更新流程"""
    logger = setup_logger()
    
    try:
        logger.info("开始每日更新流程...")
        logger.info("更新流程包括:")
        logger.info("  1. TuShare 日线数据拉取与落地（内含拆分 processed）")  
        logger.info("  2. 日线技术指标更新")
        logger.info("  3. 周线数据与指标更新")
        logger.info("  4. 技术评分刷新")
        logger.info("  5. 策略信号与市场结构更新")
        total_start_time = time.time()
        
        # 创建配置实例
        config = Config()
        logger.info(f"数据路径: {config.DATA_PATH}")
        
        # 定义要运行的脚本列表，按照指定顺序
        # 日线数据和指标更新先执行
        # 然后进行周线/月线数据生成和指标计算  
        # 最后更新策略信号和市场结构
        scripts = [
            "run_tushare_daily_fetch.py",  # 1. TuShare 日线数据拉取（内部会拆分到 processed）
            "update_indicators.py",        # 2. 计算日线技术指标
            "update_weekly_data.py",       # 3. 生成周线基础数据
            "update_weekly_indicators.py", # 4. 计算周线技术指标
            "update_monthly_data.py",      # 5. 生成月线基础数据
            "update_monthly_indicators.py",# 6. 计算月线技术指标
            "update_technical_score.py",   # 7. 计算技术评分（在所有指标计算完成后）
            "update_strategy_signals.py",  # 8. 更新策略信号
            "update_market_structure.py",  # 9. 更新市场结构（最后执行）
            "run_trend_liquidity_hmm.py"   # 10. 计算趋势流动性 HMM（放在最后）
        ]
        
        # 确保数据目录存在
        os.makedirs(config.DATA_PATH, exist_ok=True)
        os.makedirs(os.path.join(config.DATA_PATH, 'processed'), exist_ok=True)
        os.makedirs(os.path.join(config.DATA_PATH, 'cache'), exist_ok=True)
        os.makedirs(os.path.join(config.DATA_PATH, 'weekly'), exist_ok=True)  # 周线数据目录
        os.makedirs(os.path.join(config.DATA_PATH, 'monthly'), exist_ok=True)  # 月线数据目录
        os.makedirs(os.path.join(config.DATA_PATH, 'reports'), exist_ok=True)  # 报告目录
        
        # 依次运行每个脚本
        script_descriptions = {
            "run_tushare_daily_fetch.py": "拉取 TuShare 日线数据（含拆分）",
            "update_indicators.py": "计算日线技术指标", 
            "update_weekly_data.py": "生成周线基础数据",
            "update_weekly_indicators.py": "计算周线技术指标",
            "update_monthly_data.py": "生成月线基础数据",
            "update_monthly_indicators.py": "计算月线技术指标",
            "update_technical_score.py": "计算技术评分",
            "update_strategy_signals.py": "更新策略信号",
            "update_market_structure.py": "更新市场结构数据",
            "run_trend_liquidity_hmm.py": "计算趋势流动性 HMM 状态与转移矩阵"
        }
        
        for i, script in enumerate(scripts, 1):
            description = script_descriptions.get(script, script)
            logger.info(f"=== 步骤 {i}/{len(scripts)}: {description} ===")
            
            success = run_script(script, logger, config)
            if not success:
                logger.error(f"{script} 运行失败，中止更新流程")
                return False
            
            logger.info(f"步骤 {i} 完成")
            
            # 在脚本之间添加短暂的暂停，让系统有时间释放资源
            time.sleep(2)
        
        total_end_time = time.time()
        total_time = total_end_time - total_start_time
        hours, remainder = divmod(total_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        
        logger.info(f"每日更新流程全部完成！总耗时: {int(hours)}小时{int(minutes)}分钟{seconds:.2f}秒")
        return True
        
    except Exception as e:
        logger.error(f"每日更新流程出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    try:
        success = daily_update()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"程序发生错误: {e}")
        sys.exit(1) 
