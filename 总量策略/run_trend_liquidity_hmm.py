import logging
import os
import sys
import time
import traceback
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from trend_liquidity_hmm_analysis import (
    DEFAULT_OUTPUT_CSV,
    DEFAULT_OUTPUT_DURATIONS,
    DEFAULT_OUTPUT_FUTURE,
    DEFAULT_OUTPUT_TRANSITIONS,
    run_hmm_analysis,
)


def setup_logger() -> logging.Logger:
    """配置日志输出到控制台与文件。"""
    log_dir = os.path.join(BASE_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"run_trend_liquidity_hmm_{datetime.now().strftime('%Y%m%d')}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


def main() -> bool:
    logger = setup_logger()
    logger.info("开始执行趋势流动性 HMM 分析...")
    start_time = time.time()

    try:
        output_dir = os.path.dirname(DEFAULT_OUTPUT_CSV) or "."
        os.makedirs(output_dir, exist_ok=True)

        result = run_hmm_analysis(use_latest=True)

        elapsed = time.time() - start_time
        minutes, seconds = divmod(elapsed, 60)
        hours, minutes = divmod(minutes, 60)

        logger.info("HMM 分析完成，状态数量: %s", result.n_states)
        logger.info("输出文件: %s", DEFAULT_OUTPUT_CSV)
        logger.info("输出转移矩阵: %s", DEFAULT_OUTPUT_TRANSITIONS)
        logger.info("输出状态持续统计: %s", DEFAULT_OUTPUT_DURATIONS)
        logger.info("输出未来概率: %s", DEFAULT_OUTPUT_FUTURE)
        logger.info("耗时: %d小时 %d分钟 %.2f秒", int(hours), int(minutes), seconds)
        return True

    except Exception as exc:  # noqa: BLE001
        logger.error("趋势流动性 HMM 分析失败: %s", exc)
        logger.error(traceback.format_exc())
        return False


if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
