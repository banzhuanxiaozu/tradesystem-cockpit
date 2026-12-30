#!/usr/bin/env python3
# coding: utf-8

"""
批量清理月线数据中重复的月份记录，每月仅保留最后一个交易日。
"""

import argparse

from config.config import Config
from utils.data_processor import DataProcessor


def main():
    parser = argparse.ArgumentParser(description="批量清理月线数据重复记录")
    parser.add_argument("--workers", "-w", type=int, default=4, help="并行线程数，默认4")
    args = parser.parse_args()

    config = Config()
    processor = DataProcessor(config.DATA_PATH)

    success, error, details = processor.clean_all_duplicate_monthly_data(max_workers=args.workers)

    print("\n清理完成：")
    print(f"成功 {success}，失败 {error}")
    if details:
        print("失败详情(最多前10条)：")
        for item in details[:10]:
            print(f"  - {item}")

    return 0 if error == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
