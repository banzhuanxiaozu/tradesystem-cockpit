# 周线数据更新功能说明

## 功能概述

周线更新功能已从 `update_stock_data.py` 中独立出来，形成了独立的更新模块 `update_weekly_data.py`，并集成到了 `daily_update.py` 的日常更新流程中。

## 目录结构

```
data/
├── cache/              # 原始缓存数据
├── processed/          # 日线数据
│   └── {stock_code}_daily.pkl
├── weekly/             # 周线数据（独立存储）
│   └── {stock_code}_weekly.pkl
└── reports/            # 更新报告
    └── weekly_update_report_*.json
```

## 使用方法

### 1. 独立运行周线更新

```bash
# 标准模式（处理所有股票）
python update_weekly_data.py

# 测试模式（只处理少数股票）
python update_weekly_data.py --test

# 详细输出模式
python update_weekly_data.py --verbose

# 指定并发线程数
python update_weekly_data.py --workers 6

# 组合参数
python update_weekly_data.py --test --verbose --workers 2
```

### 2. 完整日常更新流程

```bash
python daily_update.py
```

**更新顺序：**
1. `update_stock_data.py` - 日线数据更新
2. `update_indicators.py` - 技术指标更新
3. `update_strategy_signals.py` - 策略信号更新
4. `update_weekly_data.py` - **周线数据更新**
5. `update_market_structure.py` - 市场结构更新

## 功能特性

### 1. 性能优化
- **并行处理**：支持多线程处理，默认4个线程
- **增量更新**：只处理有变化的数据，提高效率
- **批量操作**：一次性读取所有日线数据进行转换

### 2. 数据质量保证
- **OHLCV合并规则**：严格按照标准规则合并
  - 开盘价：本周第一个交易日开盘价
  - 最高价：本周最高价
  - 最低价：本周最低价  
  - 收盘价：本周最后一个交易日收盘价
  - 成交量/额：本周累计值

### 3. 监控和报告
- **进度显示**：使用进度条显示处理进度
- **详细日志**：生成详细的处理日志
- **统计报告**：生成JSON格式的更新报告
- **错误处理**：完善的错误处理和恢复机制

### 4. 灵活配置
- **测试模式**：只处理少数股票用于测试
- **并发控制**：可调整线程数适应系统性能
- **详细输出**：可控制日志详细程度

## 配置说明

### config.py 中的相关配置
```python
# 周线数据配置
UPDATE_WEEKLY_DATA = False  # 周线更新已独立，不在日线更新中执行
WEEKLY_DATA_PATH = None     # 自动设置为 data/weekly
```

## 报告文件

更新完成后会在 `data/reports/` 目录生成报告文件：
```json
{
  "update_time": "2025-08-27T12:56:27.827549",
  "total_processed": 5419,
  "success_count": 5415,
  "error_count": 4,
  "duration_seconds": 45.23,
  "error_stocks": [],
  "success_details": []
}
```

## 日志文件

日志文件保存在 `logs/weekly_update_YYYYMMDD.log`，包含：
- 处理进度信息
- 成功/失败统计
- 详细的错误信息
- 性能统计数据

## 故障排除

### 1. 常见问题

**问题：脚本执行失败**
```bash
# 检查Python环境
python --version

# 检查依赖包
python -c "import pandas, tqdm, concurrent.futures; print('依赖包正常')"
```

**问题：没有日线数据**
```bash
# 确保先运行日线更新
python update_stock_data.py
```

**问题：周线目录不存在**
```bash
# 手动创建目录（通常会自动创建）
mkdir -p data/weekly
```

### 2. 性能调优

**内存不足时：**
- 减少并发线程数：`--workers 2`
- 使用测试模式先验证：`--test`

**处理速度慢时：**
- 增加并发线程数：`--workers 8`
- 检查磁盘I/O性能

## 技术实现

### 核心算法
1. **增量更新**：比较已有周线数据的最后日期，只处理新增部分
2. **数据合并**：使用pandas的resample功能进行高效转换
3. **并发处理**：使用ThreadPoolExecutor实现多线程处理
4. **错误隔离**：单个股票处理失败不影响其他股票

### 关键类和方法
- `DataProcessor.update_weekly_incremental()` - 增量更新方法
- `DataProcessor.save_weekly_data()` - 周线数据保存
- `process_single_stock()` - 单股票处理函数
- `update_weekly_data_batch()` - 批量更新主函数

## 更新历史

- **v1.0** - 周线功能集成在日线更新中
- **v2.0** - 周线功能独立化，提升性能和可维护性

## 注意事项

1. **数据依赖**：周线更新依赖日线数据，请确保先运行日线更新
2. **存储空间**：周线数据会占用额外存储空间，大约是日线数据的20%
3. **更新时机**：建议在日线数据更新完成后立即运行周线更新
4. **并发限制**：避免同时运行多个周线更新实例