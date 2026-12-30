import os
import sys
from pathlib import Path

from update import run_preflight, setup_logger


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    data_path = Path(os.environ.get("DATA_PATH", base_dir / "总量策略" / "data")).expanduser().resolve()

    logger = setup_logger(base_dir)
    logger.info("运行独立预检...")

    ok = run_preflight(base_dir, data_path, logger)
    if ok:
        logger.info("预检通过。")
        return 0

    logger.error("预检未通过，请根据日志修复后重试。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
