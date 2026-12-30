import os
import sys
from importlib import import_module
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
project_path = str(PROJECT_ROOT)
if project_path not in sys.path:
    sys.path.insert(0, project_path)

if __name__ == "__main__":
    module = import_module("tushare.split_daily_to_pkl")
    args = ["split_daily_to_pkl.py"]
    data_path = os.environ.get("DATA_PATH")
    user_args = sys.argv[1:]
    if "--workers" not in user_args:
        args.extend(["--workers", "12"])
    if data_path:
        processed_dir = Path(data_path) / "processed"
        args.extend(["--output-dir", str(processed_dir)])
    args.extend(user_args)
    sys.argv = args
    module.main()
