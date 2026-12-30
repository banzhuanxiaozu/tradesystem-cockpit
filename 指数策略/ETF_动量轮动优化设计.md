# ETF 动量轮动策略优化设计

> 基于《固收+：“可靠”的动量ETF轮动及Agent检验实践》（2026.7.5）优化
> 结构：**纯权益**（不含 80/20 固收+结构）
> 适用对象：`/Users/xuefengyuan/Desktop/TradeSystem_macOS20260119/指数策略/momentum_rotation_strategy.py`

---

## 1. 当前策略分析

### 1.1 现有逻辑
`momentum_rotation_strategy.py` 的核心规则：
- 回溯周期：22 个交易日（约 1 个月）
- 选股：月度收益率 > 10%且排名前 8 的指数
- 配置：等权重
- 调仓：每周五
- 卖出：POSITION < 50（与另一套 Position 系统偶合）

### 1.2 主要弱点
1. **回溯维度过短**：22 日收益率对于 ETF 轮动偏短，容易被短期噪声干扰。
2. **相关性未去除**：前 8 名可能集中在同一大类（如科技、创业板），组合质量下降。
3. **缺乏强制分散**：纯权益也需要在 A股、港股、海外之间分散，当前未体现。
4. **等权重风险敏感**：高波动品种对组合贡献过大，拉高回撤。
5. **止损机制简单**：只依赖 POSITION < 50，缺乏事中动量衰退的快速响应。

---

## 2. 中金文章核心启示

1. **只用 1 个参数——动量**，常用 144 日涨幅、52 周高点距离、半年涨幅。
2. **组合管理决定策略“可靠性”**：
   - 去重：同指数只保留流动性最好的 ETF。
   - 去高相关：相关系数 > 0.9 跳过。
   - 强制分散：A股、港股、海外、商品皆有上限。
   - 逆波动权重：拉平每个品种的风险敒口。
   - 止损补位：跌破 55 日均线且动量排名跌出 30% 分位数时踢除。

---

## 3. 优化方案设计

### 3.1 动量因子升级

采用 **双因子综合评分**，同时考虑中长期趋势和高点距离：

```
MomentumScore = 0.6 * Ret144 + 0.4 * Dist52W
```

其中：
- `Ret144` = 近 144 个交易日消润幅
- `Dist52W` = 当前价格 / 过去 52 周最高点 - 1（负值表示距离高点还有多远）

**理由**：144 日动量捕捉中等周期趋势，52 周高点距离衡量价格强度和趋势延续性。

### 3.2 去重与相关性过滤

对候选指数按动量排序后，从高到低扫描：

```python
selected = []
for code in sorted_candidates:
    if len(selected) >= max_positions:
        break
    # 同指数去重
    if code in already_selected_underlying_index:
        continue
    # 高相关跳过
    if any(corr_matrix[code][s] > 0.9 for s in selected):
        continue
    selected.append(code)
```

实现细节：
- 相关系数计算窗口：60 日（等底滚动）
- 相关性阈值：0.9
- 每次调仓前更新相关矩阵

### 3.3 纯权益的强制分散约束

按资产/地域划分候选 ETF：

| 类别 | 例子 | 上限 |
|------|------|------|
| A股宽基 | 沪深300、中证500、创业板指、科创50 | 3 只 |
| A股行业 | 消费、医药、科技、新能源、金融 | 与宽基共享 3 只上限 |
| 港股 | 恒生科技、恒生指数 | 1 只 |
| 海外权益 | 纳指 100、标普 500、日经 225 | 1 只 |

**纯权益调整：**不含商品和债券，但尽可能要求每次调仓后 A股/港股/海外 三个方向至少合计 2 个方向有配置，避免赋完全单一方向。

### 3.4 权重计算：逆波动率加权

对选中的 `N` 只 ETF，计算每只 ETF 的 22 日滚动收益率标准差 `σ_i`。

```python
inv_vol = 1 / σ_i
weight_i = inv_vol_i / sum(inv_vol)
```

**考虑到费率差异：**
海外权益 ETF（如 QDII）通常年化波动率低于 A股行业 ETF。逆波动率加权会自动给予海外品种更高权重，但纯权益结构中也需要上面的地域分散约束来平衡。

### 3.5 止损 + 补位

在两种情况下将持仓品种踢出：

1. **重调日检查**：
   - 条件 A：价格 < 55 日移动均线
   - 条件 B：动量排名在所有候选中低于 30% 分位数
   - 同时满足 A 和 B 时踢除，并按去重、分散、逆波动率规则补入新品种。

2. **事中紧急止损（可选）**：
   - 某个品种单日跌幅 > 5%且跌破 55 日均线，则当日结束前组合内踢除。
   - 此功能需要组合的实时监控。

### 3.6 调仓频率

建议维持 **周度调仓**（每周五）或 **月度调仓**（每月末一个交易日）：
- 周度：响应更快，费率稍高
- 月度：跟随文章设定，振荡与过度交易更小

---

## 4. 参数体系

| 参数 | 默认值 | 说明 |
|------|------|------|
| `momentum_lookback` | 144 日 | 动量回溯维度 |
| `momentum_52w_high_weight` | 0.4 | 52 周高点距离权重 |
| `momentum_return_weight` | 0.6 | 144 日收益率权重 |
| `max_positions` | 5 | 最大持仓数量 |
| `min_momentum_score` | 0.0 | 最小动量得分（高于 0 才能入选） |
| `corr_window` | 60 日 | 相关系数计算窗口 |
| `corr_threshold` | 0.9 | 高相关跳过阈值 |
| `max_a_share` | 3 | A股宽基+行业最大数量 |
| `max_hk` | 1 | 港股最大数量 |
| `max_overseas` | 1 | 海外权益最大数量 |
| `vol_window` | 22 日 | 波动率计算窗口 |
| `weight_method` | `inverse_vol` | `equal_weight` / `inverse_vol` |
| `stop_ma_window` | 55 日 | 止损均线窗口 |
| `stop_rank_percentile` | 0.30 | 动量排名低于 30% 时触发止损 |
| `rebalance_freq` | `weekly` | `weekly` / `monthly` |
| `rebalance_day` | 4 | 0=周一，4=周五 |
| `commission_rate` | 0.02% | 单边手续费 |

---

## 5. 实现路径

### 5.1 文件结构

在 `/Users/xuefengyuan/Desktop/TradeSystem_macOS20260119/指数策略/` 下新增：

```
指数策略/
├── momentum_rotation_strategy_v2.py      # 优化后的策略类
├── momentum_rotation_backtest_v2.py       # 回测引擎
├── momentum_rotation_config.yaml         # 参数配置
├── etf_universe.csv                       # 候选 ETF/指数池定义
└── momentum_rotation_optimization_report.md  # 回测报告
```

### 5.2 数据准备

`etf_universe.csv` 示例：

```csv
code,name,category,underlying_index,market
000300,沪深300ETF,宽基,沪深300,A股
000905,中证500ETF,宽基,中证500,A股
159915,创业板ETF,宽基,创业板,A股
512010,医药ETF,行业,医药生物,A股
513100,纳指ETF,海外,纳斯达克,海外
513130,恒生科技ETF,港股,恒生科技,港股
```

### 5.3 策略类流程

```python
class MomentumRotationStrategyV2:
    def __init__(self, config):
        self.config = config
        self.positions = {}
    
    def calculate_momentum_score(self, df):
        # 144 日消润幅 + 52 周高点距离
        ret_144 = df['close'].iloc[-1] / df['close'].iloc[-144] - 1
        high_52w = df['high'].tail(252).max()
        dist_52w = df['close'].iloc[-1] / high_52w - 1
        return 0.6 * ret_144 + 0.4 * dist_52w
    
    def filter_correlation(self, candidates, price_data):
        # 滚动 60 日相关系数去高相关
        ...
    
    def apply_diversification(self, candidates, category_map):
        # A股、港股、海外上限
        ...
    
    def inverse_volatility_weights(self, selected, price_data):
        # 逆波动率加权
        ...
    
    def stop_loss_check(self, code, df, all_scores):
        # 跌破 55 日均线 + 动量排名 < 30%
        ...
    
    def rebalance(self, date, price_data):
        # 每周五/每月末生成调仓信号
        ...
```

### 5.4 回测引擎

回测引擎需要记录：
- 每日组合净值
- 每次调仓记录（日期、持仓、权重、换仓原因）
- 交易费用
- 最大回撤、Calmar、波动率
- 年化收益率

### 5.5 Agent 检验流程

策略完成后，自动执行以下可靠性检验：
1. **起点依赖测试**：滚动 5 个不同起点，观察净值曲线形状是否稳定。
2. **调仓日偏移测试**：将调仓日向前/向后平移 1-2 天，检验策略对交易日敏感度。
3. **参数扰动测试**：144 日 ± 20 日，0.9 相关性 ± 0.05，30% 止损 ± 10% 。
4. **消融实验**：分别去掉去重、分散、逆波动率、止损中的一项，量化每项的贡献。

---

## 6. 与现有系统的整合

### 6.1 数据整合
利用现有的 `processed_weekly/` 和 `processed_data/` 数据，对 `momentum_rotation_strategy.py` 进行升级。

### 6.2 UI 整合
可以在 `index_rotation_ui.py` 中增加选项：
- 动量算法（纯 144 日 / 144+52W 混合）
- 去相关开关
- 分散约束配置
- 权重方式（等权 / 逆波动率）
- 止损参数

### 6.3 与 Position 系统的关系
当前 `momentum_rotation_strategy.py` 中仍保留 `POSITION < 50` 的卖出判断。
优化方案可完全独立运行，也可与 Position 信号结合：
- 主观点：动量、分散、逆波动率、止损
- 辅助筛选：只考虑 POSITION >= 50 的品种进入候选池

---

## 7. 预期改进

参考中金文章结论，优化后纯权益轮动策略预期实现：
- **回撤控制**：通过去相关、逆波动率、止损，预期最大回撤低于原策略。
- **收益质量**：Calmar 比提升。
- **可解释性**：参数少、逻辑清晰，便于后续跟踪。

---

## 8. 下一步行动

1. 确认候选 ETF/指数池清单（特别是海外、港股可用品种）。
2. 确认优化参数默认值。
3. 开发 `momentum_rotation_strategy_v2.py` 并与现有 `index_rotation_ui.py` 整合。
4. 运行回测并生成 Agent 检验报告。
