import argparse
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def setup_logger(base_dir: Path) -> logging.Logger:
    """配置日志"""
    log_dir = base_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f'main_update_{datetime.now().strftime("%Y%m%d")}.log'

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def _check_imports(modules: Iterable[str]) -> Tuple[bool, List[str]]:
    missing = []
    for mod in modules:
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    return (len(missing) == 0, missing)


def _find_tushare_token(base_dir: Path) -> Optional[str]:
    candidates = [
        os.environ.get("TUSHARE_TOKEN", "").strip(),
        (base_dir / ".tushare_token").read_text(encoding="utf-8").strip()
            if (base_dir / ".tushare_token").exists() else "",
        (base_dir / "config" / "tushare_token.txt").read_text(encoding="utf-8").strip()
            if (base_dir / "config" / "tushare_token.txt").exists() else "",
        (Path.home() / ".tushare_token").read_text(encoding="utf-8").strip()
            if (Path.home() / ".tushare_token").exists() else "",
    ]
    for token in candidates:
        if token:
            return token
    return None


def run_preflight(base_dir: Path, data_path: Path, logger: logging.Logger) -> bool:
    """基础检查：依赖、凭据、目录权限，并给出修复建议"""
    ok = True
    hints: list[str] = []

    py_major, py_minor = sys.version_info[:2]
    if (py_major, py_minor) < (3, 10):
        logger.error("Python 版本过低，检测到 %s.%s，推荐 >= 3.10", py_major, py_minor)
        ok = False
        hints.append("升级到 Python 3.10+ (建议 3.10/3.11)，重新创建虚拟环境后安装依赖")

    deps_ok, missing = _check_imports(["pandas", "tushare", "pyarrow", "hmmlearn", "sklearn"])
    if not deps_ok:
        logger.error("缺少依赖: %s", ", ".join(missing))
        ok = False
        install_cmd = f"pip install {' '.join(missing)}"
        hints.append(f"在当前环境安装缺失包：{install_cmd}")
    else:
        logger.info("依赖检查通过")

    token = _find_tushare_token(base_dir)
    if not token:
        logger.error("未找到 TuShare Token，请设置环境变量 TUSHARE_TOKEN 或在项目根目录放置 .tushare_token")
        ok = False
        hints.append("设置 TuShare 凭据：在根目录写入 .tushare_token 或导出环境变量 TUSHARE_TOKEN=<你的token>")
    else:
        logger.info("TuShare Token 检查通过")

    data_path.mkdir(parents=True, exist_ok=True)
    if not os.access(data_path, os.W_OK):
        logger.error("数据目录不可写: %s", data_path)
        ok = False
        hints.append(f"确保数据目录可写：{data_path}，检查磁盘权限/挂载或以可写用户运行")
    else:
        logger.info("数据目录就绪: %s", data_path)

    index_data_dir = base_dir / "指数策略" / "csi_data"
    index_data_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(index_data_dir, os.W_OK):
        logger.error("指数数据目录不可写: %s", index_data_dir)
        ok = False
        hints.append(f"确保指数数据目录可写：{index_data_dir}")

    index_excels = [
        base_dir / "指数策略" / "代码清单" / "申万指数.xlsx",
        base_dir / "指数策略" / "代码清单" / "ETF代码.xlsx",
    ]
    for p in index_excels:
        if not p.exists():
            logger.error("缺少指数清单文件: %s", p)
            ok = False
            hints.append(f"补齐指数清单文件：放置 {p.name} 至 {p.parent}")

    if not ok and hints:
        logger.info("可尝试的解决方案：")
        for hint in hints:
            logger.info("- %s", hint)

    return ok


def run_script(script_path: Path, logger: logging.Logger, extra_env: Optional[Dict[str, str]] = None) -> bool:
    """运行指定的脚本并记录结果"""
    logger.info(f"\n{'='*50}")
    logger.info(f"开始运行 {script_path}...")
    logger.info(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    start_time = time.time()

    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    # Improve Windows Chinese-path/console compatibility.
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    try:
        subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            cwd=script_path.parent,
            env=env,
        )

        elapsed_time = time.time() - start_time
        minutes, seconds = divmod(elapsed_time, 60)
        hours, minutes = divmod(minutes, 60)

        logger.info(f"\n{'='*50}")
        logger.info(f"{script_path} 运行完成")
        logger.info(f"耗时: {int(hours)}小时 {int(minutes)}分钟 {seconds:.2f}秒")
        logger.info(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        return True

    except subprocess.CalledProcessError as e:
        elapsed_time = time.time() - start_time
        minutes, seconds = divmod(elapsed_time, 60)
        hours, minutes = divmod(minutes, 60)

        logger.error(f"\n{'='*50}")
        logger.error(f"{script_path} 运行失败，退出码: {e.returncode}")
        logger.error(f"耗时: {int(hours)}小时 {int(minutes)}分钟 {seconds:.2f}秒")
        logger.error(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        return False

    except Exception as e:  # noqa: BLE001
        elapsed_time = time.time() - start_time
        minutes, seconds = divmod(elapsed_time, 60)
        hours, minutes = divmod(minutes, 60)

        logger.error(f"\n{'='*50}")
        logger.error(f"{script_path} 运行出错: {e}")
        logger.error(f"耗时: {int(hours)}小时 {int(minutes)}分钟 {seconds:.2f}秒")
        logger.error(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="更新总控入口")
    parser.add_argument("--data-path", help="自定义数据目录（覆盖 DATA_PATH，用于总量策略）")
    parser.add_argument("--skip-preflight", action="store_true", help="跳过启动前检查")
    parser.add_argument("--dry-run", action="store_true", help="仅检查/打印将执行的脚本，不真正更新")
    return parser.parse_args()


def main_update():
    """执行主更新流程"""
    base_dir = Path(__file__).resolve().parent
    args = parse_args()
    data_path = Path(args.data_path).expanduser().resolve() if args.data_path else (base_dir / "总量策略" / "data")

    logger = setup_logger(base_dir)

    if not args.skip_preflight:
        logger.info("开始启动前检查...")
        if not run_preflight(base_dir, data_path, logger):
            logger.error("启动前检查未通过，退出。")
            return False
        logger.info("启动前检查通过。")

    try:
        logger.info("\n" + "="*50)
        logger.info("开始执行全部更新流程")
        logger.info(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("="*50)

        total_start_time = time.time()

        scripts = [
            base_dir / "指数策略" / "update.py",
            base_dir / "总量策略" / "daily_update.py",
            base_dir / "update_all_market_signal_monitor.py",
        ]

        results = []
        extra_env = {"DATA_PATH": str(data_path)}

        if args.dry_run:
            logger.info("DRY-RUN 模式：不执行更新，仅打印将运行的脚本清单。")
            for script in scripts:
                exists = "存在" if script.exists() else "缺失"
                logger.info("- %s (%s)", script, exists)
            return all(script.exists() for script in scripts)

        for script in scripts:
            env = extra_env if script.name == "daily_update.py" else None
            success = run_script(script, logger, extra_env=env)
            results.append((script, success))

            if not success:
                logger.error("检测到更新失败，停止后续流程：%s", script)
                return False

            time.sleep(5)

        total_time = time.time() - total_start_time
        hours, remainder = divmod(total_time, 3600)
        minutes, seconds = divmod(remainder, 60)

        logger.info("\n" + "="*50)
        logger.info("全部更新流程执行完成")
        logger.info(f"开始时间: {datetime.fromtimestamp(total_start_time).strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"总耗时: {int(hours)}小时 {int(minutes)}分钟 {seconds:.2f}秒")

        success_count = sum(1 for _, success in results if success)
        logger.info(f"脚本执行情况: {success_count}/{len(scripts)} 成功")

        for script, success in results:
            status = "成功" if success else "失败"
            logger.info(f"- {script}: {status}")

        logger.info("="*50)

        return all(success for _, success in results)

    except Exception as e:  # noqa: BLE001
        logger.error(f"更新流程出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


if __name__ == "__main__":
    try:
        success = main_update()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n程序被用户中断")
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        print(f"程序发生错误: {e}")
        import traceback
        print(traceback.format_exc())
        sys.exit(1)
