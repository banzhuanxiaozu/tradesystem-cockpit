#!/usr/bin/env python3
"""
便捷启动脚本：从项目根目录运行指数策略里的 run_crowding_dashboard.py。
"""

import os
import subprocess
import sys


def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    target = os.path.join(root_dir, "指数策略", "run_crowding_dashboard.py")

    if not os.path.isfile(target):
        sys.stderr.write(f"[ERROR] 找不到目标脚本: {target}\n")
        sys.exit(1)

    cmd = [sys.executable, target, *sys.argv[1:]]
    # 直接将退出码透传
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
