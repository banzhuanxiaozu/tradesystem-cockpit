# 归档：U14 稳健版（季度 period_end）

本目录用于归档本次“稳健版”轮动方案的参数与回测产物。

## 稳健版参数

- 参数文件：`归档_20260105_稳健版/params/u14_稳健版_core3_buffer4_period_end_min_trades.json`
- 下一季度（以 `2025-12-31` 作为季度末决策日）的交易池：`980017,000941,930986,930713`

## 关键回测文件（Excel）

- Walk-forward（训练 2019-2021 / 测试 2022-2025）：`归档_20260105_稳健版/xlsx/walk_forward_check_U14_period_end_core3_buffer4.xlsx`
- 全样本对比（2019-2025，稳健版 vs 固定4）：`归档_20260105_稳健版/xlsx/u14_rotation_core3_buffer4_vs_fixed4_full_2019-2025.xlsx`

## 复现（可选）

如需复现该 Walk-forward 结果（生成 `walk_forward_check_*.xlsx`），可参考原配置：

```bash
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 walk_forward_overfit_check.py \\
  --frequency quarterly --rebalance-timing period_end --pool-size 4 --core-slots 3 \\
  --corr-threshold 0.90 --buffer 4 --trials 3000 --alpha 1 --seed 7
```

