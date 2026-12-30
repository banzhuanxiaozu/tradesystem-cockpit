"""
修复指数数据中缺失的high/low字段
用close值回填缺失的high和low
"""
import pandas as pd
import os

# 需要修复的指数文件
FILES_TO_FIX = [
    "指数策略/csi_data/H11059-中证工业有色金属主题指数收益率.csv",
    "指数策略/csi_data/H30007-中证芯片产业指数收益率.csv",
    "指数策略/csi_data/H30022-中证800银行指数收益率.csv",
    "指数策略/csi_data/H30184-中证全指半导体产品与设备指数收益率.csv",
]


def fix_missing_high_low(file_path: str) -> dict:
    """
    修复单个文件中缺失的high/low数据

    Returns:
        修复统计信息
    """
    if not os.path.exists(file_path):
        return {"file": file_path, "status": "文件不存在", "fixed": 0}

    # 读取数据
    df = pd.read_csv(file_path)

    # 统计修复前的缺失数量
    high_missing_before = df['high'].isna().sum()
    low_missing_before = df['low'].isna().sum()

    # 用close回填缺失的high和low
    df['high'] = df['high'].fillna(df['close'])
    df['low'] = df['low'].fillna(df['close'])

    # 保存修复后的数据
    df.to_csv(file_path, index=False, encoding='utf-8-sig')

    return {
        "file": os.path.basename(file_path),
        "status": "修复完成",
        "high_fixed": int(high_missing_before),
        "low_fixed": int(low_missing_before),
        "total_rows": len(df)
    }


def main():
    print("=" * 60)
    print("开始修复指数数据中缺失的high/low字段")
    print("=" * 60)

    results = []
    for file_path in FILES_TO_FIX:
        print(f"\n处理文件: {file_path}")
        result = fix_missing_high_low(file_path)
        results.append(result)

        if result["status"] == "修复完成":
            print(f"  - 修复high缺失: {result['high_fixed']}条")
            print(f"  - 修复low缺失: {result['low_fixed']}条")
            print(f"  - 总行数: {result['total_rows']}")
        else:
            print(f"  - 状态: {result['status']}")

    print("\n" + "=" * 60)
    print("修复完成汇总")
    print("=" * 60)

    total_fixed = sum(r.get('high_fixed', 0) for r in results)
    print(f"共修复 {total_fixed} 条记录的high/low缺失")

    return results


if __name__ == '__main__':
    main()
