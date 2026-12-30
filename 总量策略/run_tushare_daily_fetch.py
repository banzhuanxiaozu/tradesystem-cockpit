import os
import sys
from importlib import import_module
from pathlib import Path
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
project_path = str(PROJECT_ROOT)
if project_path not in sys.path:
    sys.path.insert(0, project_path)

if __name__ == "__main__":
    user_args = sys.argv[1:]

    # 1) 拉日线行情
    module = import_module("tushare.update_tushare_data")
    args = ["update_tushare_data.py", "daily", "--workers", "3", "--min-interval", "0.2"]
    args.extend(user_args)
    sys.argv = args
    module.main()

    # 1.5) 将最新日线拆分到 processed，避免 daily_basic 先落空行
    split_cmd = [sys.executable, str(PROJECT_ROOT / "总量策略" / "run_tushare_split_daily.py")]
    print(f"[INFO] 拆分日线到 processed：{' '.join(split_cmd)}")
    try:
        subprocess.run(split_cmd, check=False)
    except Exception as exc:
        print(f"[WARN] 拆分日线失败：{exc}")

    # 2) 按交易日批量拉 daily_basic 并合并到 processed
    #    - 默认：latest 交易日单日模式
    #    - 若用户传了 --start-date / --end-date，则使用区间模式，复用参数
    start_date = None
    end_date = None
    for i, arg in enumerate(user_args):
        if arg in ("--start-date", "--start"):
            if i + 1 < len(user_args):
                start_date = user_args[i + 1]
        if arg == "--end-date":
            if i + 1 < len(user_args):
                end_date = user_args[i + 1]

    basic_cmd = [sys.executable, str(PROJECT_ROOT / "总量策略" / "run_tushare_daily_basic.py")]
    if start_date:
        basic_cmd += ["--mode", "range", "--start-date", start_date]
        if end_date:
            basic_cmd += ["--end-date", end_date]
    else:
        basic_cmd += ["--mode", "by-date"]

    # 默认 8 线程合并 daily_basic，如需调整可在命令行传入 --workers 覆盖
    basic_cmd += ["--workers", "8"]

    print(f"[INFO] 开始拉取 daily_basic：{' '.join(basic_cmd)}")
    try:
        subprocess.run(basic_cmd, check=False)
    except Exception as exc:
        print(f"[WARN] 触发 daily_basic 失败：{exc}")
