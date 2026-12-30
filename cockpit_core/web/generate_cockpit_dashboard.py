#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
综合投资驾驶舱看板

整合：
- 指数市场概况 + 策略信号
- 指数轮动回测净值 + 最新持仓
- 自选股策略信号

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/web/generate_cockpit_dashboard.py
    open data_lake/export/cockpit_dashboard.html
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cockpit_core.utils.paths import EXPORT_DIR, SIGNALS_DIR, BACKTEST_DIR, index_enriched_parquet_path
from cockpit_core.utils.io import read_json
from cockpit_core.utils.market_liquidity import get_latest_state, get_time_series


TEMPL = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>综合投资驾驶舱</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
<style>
  :root {{ --bg:#f5f6f8; --card:#ffffff; --text:#1f2937; --muted:#6b7280; --border:#e5e7eb; --accent:#2563eb; --bull:#ef4444; --bear:#22c55e; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; background:var(--bg); color:var(--text); font-size:13px; }}
  header {{ background:var(--card); border-bottom:1px solid var(--border); padding:14px 20px; display:flex; justify-content:space-between; align-items:center; position:sticky; top:0; z-index:20; }}
  h1 {{ margin:0; font-size:18px; }}
  .meta {{ color:var(--muted); font-size:12px; }}
  .grid {{ padding:16px 20px; display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; box-shadow:0 1px 2px rgba(0,0,0,0.03); }}
  .full {{ grid-column:1/-1; }}
  .two-thirds {{ grid-column:span 2; }}
  @media(min-width:1200px) {{ .two-thirds {{ grid-column:span 2; }} .one-third {{ grid-column:span 1; }} }}
  h3 {{ margin:0 0 10px 0; font-size:14px; color:var(--text); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th,td {{ padding:6px 8px; text-align:right; border-bottom:1px solid var(--border); white-space:nowrap; }}
  th {{ text-align:left; background:#f9fafb; position:sticky; top:0; }}
  td:first-child,th:first-child {{ text-align:left; }}
  tr:hover {{ background:#f9fafb; cursor:pointer; }}
  .positive {{ color:var(--bull); font-weight:600; }}
  .negative {{ color:var(--bear); font-weight:600; }}
  .badge {{ display:inline-block; padding:2px 6px; border-radius:4px; font-size:11px; font-weight:600; }}
  .badge-bull {{ background:#fee2e2; color:var(--bull); }}
  .badge-bear {{ background:#dcfce7; color:var(--bear); }}
  .badge-neutral {{ background:#f3f4f6; color:var(--muted); }}
  .signal-tag {{ display:inline-block; padding:2px 6px; border-radius:4px; background:#dbeafe; color:var(--accent); font-size:11px; margin-right:4px; }}
  .scroll {{ max-height:320px; overflow:auto; }}
  .tabs {{ display:flex; gap:6px; margin-bottom:10px; }}
  .tab {{ padding:5px 12px; border-radius:6px; cursor:pointer; background:#f3f4f6; border:1px solid transparent; font-size:12px; }}
  .tab.active {{ background:var(--accent); color:white; }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  .filters {{ display:flex; gap:8px; margin-bottom:10px; }}
  input,select {{ padding:5px 8px; border:1px solid var(--border); border-radius:6px; font-size:12px; }}
  .metric-row {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(120px,1fr)); gap:10px; }}
  .metric {{ background:#f9fafb; border-radius:8px; padding:10px; text-align:center; }}
  .metric-value {{ font-size:16px; font-weight:700; color:var(--accent); }}
  .metric-label {{ font-size:11px; color:var(--muted); margin-top:4px; }}
  .chart {{ width:100%; height:360px; }}
  .small-chart {{ width:100%; height:260px; }}
  .note {{ color:var(--muted); font-size:11px; margin-top:6px; }}
  /* 流动性观察窗口 */
  .liq-grid {{ display:grid; grid-template-columns:2fr 1fr; gap:14px; }}
  @media(max-width:768px) {{ .liq-grid {{ grid-template-columns:1fr; }} }}
  .liq-chart {{ width:100%; height:300px; }}
  .liq-metrics {{ display:flex; flex-direction:column; gap:8px; }}
  .liq-metric {{ display:flex; justify-content:space-between; align-items:center; padding:8px 10px; background:#f9fafb; border-radius:8px; }}
  .liq-metric .lbl {{ font-size:12px; color:var(--muted); }}
  .liq-metric .val {{ font-size:14px; font-weight:700; }}
  .liq-badge {{ display:inline-block; padding:3px 10px; border-radius:6px; font-size:12px; font-weight:600; }}
  .liq-badge-offensive {{ background:#fee2e2; color:#dc2626; }}
  .liq-badge-attempting {{ background:#fef3c7; color:#d97706; }}
  .liq-badge-defensive {{ background:#dbeafe; color:#2563eb; }}
  .liq-badge-winter {{ background:#e0e7ff; color:#4338ca; }}
  .liq-hint {{ background:#eff6ff; border-left:3px solid var(--accent); padding:8px 12px; border-radius:0 6px 6px 0; font-size:12px; color:#1e40af; margin-top:8px; }}
</style>
</head>
<body>
<header>
  <h1>🚀 综合投资驾驶舱</h1>
  <div class="meta">最新数据：{latest_date} ｜ 指数数量：{index_count} ｜ 策略触发：{signal_count} ｜ 自选股信号：{stock_signal_count} ｜ {liquidity_meta}</div>
</header>

<div class="grid">
  <!-- 指数市场概况 + 策略信号 -->
  <div class="card full">
    <div class="tabs">
      <div class="tab active" data-panel="panel-market">市场概况</div>
      <div class="tab" data-panel="panel-index-signals">指数策略信号 ({signal_count})</div>
      <div class="tab" data-panel="panel-stock-signals">自选股信号 ({stock_signal_count})</div>
    </div>

    <div class="panel active" id="panel-market">
      <div class="filters">
        <input type="text" id="searchInput" placeholder="搜索指数名称/代码...">
        <select id="sortSelect">
          <option value="pct_change">按涨跌幅</option>
          <option value="position">按 POSITION</option>
          <option value="adx">按 ADX</option>
        </select>
      </div>
      <div class="scroll">
        <table id="indexTable">
          <thead><tr><th>指数名称</th><th>代码</th><th>收盘</th><th>涨跌幅%</th><th>POSITION</th><th>MA5</th><th>MA20</th><th>MA60</th><th>ADX</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="panel" id="panel-index-signals">
      <div class="scroll">
        <table id="signalTable">
          <thead><tr><th>日期</th><th>策略</th><th>指数名称</th><th>代码</th><th>收盘</th><th>涨跌幅%</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="panel" id="panel-stock-signals">
      <div class="scroll">
        <table id="stockSignalTable">
          <thead><tr><th>股票</th><th>代码</th><th>收盘</th><th>盈亏%</th><th>仓位</th><th>触发策略</th><th>数据源</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- 流动性观察窗口 -->
  <div class="card full">
    <h3>📊 流动性观察</h3>
    <div class="liq-grid">
      <div id="liquidityChart" class="liq-chart"></div>
      <div class="liq-metrics" id="liquidityMetrics"></div>
    </div>
    <div class="liq-hint" id="liquidityHint"></div>
  </div>

  <!-- 轮动回测净值曲线 + 指标 -->
  <div class="card two-thirds">
    <h3>指数轮动策略回测</h3>
    <div id="rotationChart" class="chart"></div>
    <div class="note">策略：月度调仓，按 POSITION 排名选前3只，等权重配置</div>
  </div>
  <div class="card one-third">
    <h3>轮动回测指标</h3>
    <div class="metric-row" id="metricRow"></div>
    <h3 style="margin-top:14px">最新持仓</h3>
    <div class="scroll" id="holdingList" style="max-height:200px"></div>
  </div>
</div>

<script>
const indexTableData = {index_table_json};
const signalData = {signal_json};
const stockSignalData = {stock_signal_json};
const rotationData = {rotation_json};
const rotationSummary = {rotation_summary_json};
const liquidityState = {liquidity_state_json};
const liquiditySeries = {liquidity_series_json};

const tabs = document.querySelectorAll('.tab');
const panels = document.querySelectorAll('.panel');
tabs.forEach(tab => {{
  tab.addEventListener('click', () => {{
    tabs.forEach(t => t.classList.remove('active'));
    panels.forEach(p => p.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById(tab.dataset.panel).classList.add('active');
  }});
}});

function fmtPct(v) {{ return (v === undefined || v === null || v === '-') ? '-' : Number(v).toFixed(2) + '%'; }}
function fmtNum(v, d=2) {{ return (v === undefined || v === null || v === '-') ? '-' : Number(v).toFixed(d); }}
function badgeCls(p) {{ const n = Number(p); if(n > 50) return 'badge-bull'; if(n < 50) return 'badge-bear'; return 'badge-neutral'; }}

function renderIndexTable(data) {{
  const tbody = document.querySelector('#indexTable tbody');
  tbody.innerHTML = data.map(r => `
    <tr>
      <td><strong>${{r.index_name}}</strong></td>
      <td>${{r.index_code}}</td>
      <td>${{fmtNum(r.close)}}</td>
      <td class="${{r.pct_change > 0 ? 'positive' : 'negative'}">${{fmtPct(r.pct_change)}}</td>
      <td><span class="badge ${{badgeCls(r.position)}}">${{r.position}}</span></td>
      <td>${{fmtNum(r.ma5)}}</td>
      <td>${{fmtNum(r.ma20)}}</td>
      <td>${{fmtNum(r.ma60)}}</td>
      <td>${{fmtNum(r.adx)}}</td>
    </tr>
  `).join('');
}}

function renderSignalTable(data) {{
  const tbody = document.querySelector('#signalTable tbody');
  tbody.innerHTML = data.map(r => `
    <tr>
      <td>${{r.trade_date}}</td>
      <td><span class="signal-tag">${{r.strategy}}</span></td>
      <td><strong>${{r.index_name}}</strong></td>
      <td>${{r.index_code}}</td>
      <td>${{fmtNum(r.close)}}</td>
      <td class="${{r.pct_change > 0 ? 'positive' : 'negative'}">${{fmtPct(r.pct_change)}}</td>
    </tr>
  `).join('');
}}

function renderStockSignalTable(data) {{
  const tbody = document.querySelector('#stockSignalTable tbody');
  tbody.innerHTML = data.map(r => `
    <tr>
      <td><strong>${{r.name}}</strong></td>
      <td>${{r.code}}</td>
      <td>${{fmtNum(r.close)}}</td>
      <td class="${{r.pct_change > 0 ? 'positive' : 'negative'}">${{fmtPct(r.pct_change)}}</td>
      <td>${{r.position === undefined ? '-' : r.position}}</td>
      <td>${{(r.signals || '').split(',').filter(s=>s).map(s => `<span class="signal-tag">${{s}}</span>`).join('')}}</td>
      <td><span class="badge ${{r.data_source === 'online' ? 'badge-bull' : 'badge-neutral'}}">${{r.data_source}}</span></td>
    </tr>
  `).join('');
}}

function renderMetrics() {{
  const m = rotationSummary.metrics || {{}};
  const rows = [
    {{label:'总收益', value: fmtPct((m.total_return || 0) * 100)}},
    {{label:'年化收益', value: fmtPct((m.annual_return || 0) * 100)}},
    {{label:'最大回撤', value: fmtPct((m.max_drawdown || 0) * 100)}},
    {{label:'夏普', value: fmtNum(m.sharpe_ratio || 0)}},
    {{label:'波动率', value: fmtPct((m.volatility || 0) * 100)}},
    {{label:'调仓次数', value: m.rotation_count || 0}},
  ];
  document.getElementById('metricRow').innerHTML = rows.map(r => `
    <div class="metric"><div class="metric-value">${{r.value}}</div><div class="metric-label">${{r.label}}</div></div>
  `).join('');

  const holdings = rotationSummary.latest_position && rotationSummary.latest_position.holdings || {{}};
  document.getElementById('holdingList').innerHTML = Object.keys(holdings).length === 0 ? '<div class="note">无持仓</div>' :
    Object.entries(holdings).map(([k,v]) => `<div class="metric-row" style="margin-bottom:4px"><div style="text-align:left"><strong>${{k}}</strong></div><div style="text-align:right">${{(v*100).toFixed(1)}}%</div></div>`).join('');
}}

function renderRotationChart() {{
  const chart = echarts.init(document.getElementById('rotationChart'));
  const dates = rotationData.map(r => r.date);
  const net = rotationData.map(r => r.portfolio_value);
  const benchmark = rotationData.map(r => r.benchmark_value || null);
  chart.setOption({{
    tooltip: {{ trigger: 'axis' }},
    legend: {{ data: ['组合净值', '沪深300'] }},
    grid: {{ left: '6%', right: '4%', bottom: '12%' }},
    xAxis: {{ type: 'category', data: dates }},
    yAxis: {{ type: 'value', scale: true }},
    dataZoom: [{{ type: 'inside' }}, {{ type: 'slider' }}],
    series: [
      {{ name: '组合净值', type: 'line', data: net, smooth: true, showSymbol: false, lineStyle: {{ width: 2, color: '#2563eb' }} }},
      {{ name: '沪深300', type: 'line', data: benchmark, smooth: true, showSymbol: false, lineStyle: {{ width: 1.5, color: '#9ca3af' }} }}
    ]
  }});
  window.addEventListener('resize', () => chart.resize());
}}

function renderLiquidityChart() {{
  const chart = echarts.init(document.getElementById('liquidityChart'));
  const dates = liquiditySeries.map(r => r.date);
  const tlr = liquiditySeries.map(r => r.tlr || null);
  const kama = liquiditySeries.map(r => r.kama || null);
  const diff = liquiditySeries.map(r => r.tlr_kama_diff || null);

  // 罗盘状态区间标记
  const markAreas = [];
  let segStart = null;
  for (let i = 0; i < liquiditySeries.length; i++) {{
    const r = liquiditySeries[i];
    const state = r.market_state || '';
    if (state === '进攻' || state === '尝试') {{
      if (segStart === null) segStart = i;
    }} else {{
      if (segStart !== null) {{
        markAreas.push([{{
          xAxis: dates[segStart], itemStyle: {{ color: 'rgba(239,68,68,0.06)' }}
        }}, {{
          xAxis: dates[i-1]
        }}]);
        segStart = null;
      }}
    }}
  }}
  if (segStart !== null) {{
    markAreas.push([{{
      xAxis: dates[segStart], itemStyle: {{ color: 'rgba(239,68,68,0.06)' }}
    }}, {{
      xAxis: dates[dates.length-1]
    }}]);
  }}

  chart.setOption({{
    tooltip: {{ trigger: 'axis', axisPointer: {{ type: 'cross' }} }},
    legend: {{ data: ['TLR', 'KAMA', '差值'], top: 0 }},
    grid: {{ left: '5%', right: '5%', bottom: '12%', top: '12%' }},
    xAxis: {{ type: 'category', data: dates, axisLabel: {{ rotate: 30, fontSize: 10 }} }},
    yAxis: [
      {{ type: 'value', name: '%', min: 0, max: 100, position: 'left' }},
      {{ type: 'value', name: '差值', position: 'right', splitLine: {{ show: false }} }}
    ],
    dataZoom: [{{ type: 'inside' }}, {{ type: 'slider', height: 16, bottom: 0 }}],
    series: [
      {{
        name: 'TLR', type: 'line', data: tlr, smooth: true, showSymbol: false,
        lineStyle: {{ width: 2, color: '#2563eb' }},
        areaStyle: {{ color: 'rgba(37,99,235,0.08)' }},
        markLine: {{
          silent: true,
          data: [
            {{ yAxis: 20, lineStyle: {{ color: '#22c55e', type: 'dashed' }}, label: {{ formatter: '超卖 20%' }} }},
            {{ yAxis: 80, lineStyle: {{ color: '#ef4444', type: 'dashed' }}, label: {{ formatter: '超买 80%' }} }},
          ]
        }},
        markArea: {{ silent: true, itemStyle: {{ color: 'transparent' }}, data: markAreas }}
      }},
      {{
        name: 'KAMA', type: 'line', data: kama, smooth: true, showSymbol: false,
        lineStyle: {{ width: 1.5, color: '#f59e0b', type: 'dashed' }}
      }},
      {{
        name: '差值', type: 'bar', data: diff, yAxisIndex: 1,
        itemStyle: {{
          color: function(params) {{
            return params.value >= 0 ? 'rgba(239,68,68,0.4)' : 'rgba(34,197,94,0.4)';
          }}
        }},
        barWidth: '60%'
      }}
    ]
  }});
  window.addEventListener('resize', () => chart.resize());
}}

function renderLiquidityMetrics() {{
  const s = liquidityState;
  if (!s || s.error) {{
    document.getElementById('liquidityMetrics').innerHTML = '<div class="note">流动性数据不可用: ' + (s?.error || '未知') + '</div>';
    document.getElementById('liquidityHint').textContent = '';
    return;
  }}

  const compassCls = s.compass === 2 ? 'liq-badge-offensive' : (s.compass === 1 ? 'liq-badge-attempting' : 'liq-badge-defensive');
  const winterCls = s.winter === -1 ? 'liq-badge-winter' : 'liq-badge-defensive';
  const macdColor = s.macd_signal === '金叉' ? 'var(--bull)' : 'var(--bear)';
  const diffColor = (s.tlr_kama_diff || 0) >= 0 ? 'var(--bull)' : 'var(--bear)';

  const html = `
    <div class="liq-metric"><span class="lbl">TLR 趋势流动性</span><span class="val" style="color:var(--accent)">${{(s.tlr||0).toFixed(1)}}%</span></div>
    <div class="liq-metric"><span class="lbl">KAMA 自适应均线</span><span class="val" style="color:#f59e0b">${{(s.kama||0).toFixed(1)}}%</span></div>
    <div class="liq-metric"><span class="lbl">TLR-KAMA 差值</span><span class="val" style="color:${{diffColor}}">${{(s.tlr_kama_diff||0).toFixed(2)}}</span></div>
    <div class="liq-metric"><span class="lbl">MACD 信号</span><span class="val" style="color:${{macdColor}}">${{s.macd_signal||'-'}}</span></div>
    <div class="liq-metric"><span class="lbl">罗盘状态</span><span class="liq-badge ${{compassCls}}">${{s.compass_label||'-'}}</span></div>
    <div class="liq-metric"><span class="lbl">绝对冬季</span><span class="liq-badge ${{winterCls}}">${{s.winter_label||'-'}}</span></div>
    <div class="liq-metric"><span class="lbl">综合市场状态</span><span class="val">${{s.market_state||'-'}}</span></div>
    <div class="liq-metric"><span class="lbl">趋势个股 / 新高</span><span class="val">${{(s.trend_count||0).toFixed(0)}} / ${{(s.new_high_250||0).toFixed(0)}}</span></div>
  `;
  document.getElementById('liquidityMetrics').innerHTML = html;

  // 策略提示
  let hint = '';
  if (s.winter === -1) {{
    hint = s.macd_signal === '金叉'
      ? '绝对冬季 + 流动性微弱回暖：保持防守，关注冬季结束信号'
      : '绝对冬季：保持防御，优选低波动/高股息资产';
  }} else if (s.compass === 2) {{
    hint = '进攻状态：趋势追溯，按策略执行，可适当加仓';
  }} else if (s.compass === 1) {{
    hint = '尝试状态：轻仓试探，密切关注是否转进攻';
  }} else {{
    hint = '防守状态：保持低仓位，等待明确信号';
  }}
  document.getElementById('liquidityHint').textContent = '💡 ' + hint;
}}

renderLiquidityChart();
renderLiquidityMetrics();

function filterAndSort() {{
  const kw = document.getElementById('searchInput').value.trim().toLowerCase();
  const key = document.getElementById('sortSelect').value;
  let data = indexTableData.filter(r => r.index_name.toLowerCase().includes(kw) || r.index_code.toLowerCase().includes(kw));
  data.sort((a,b) => (Number(b[key]) || 0) - (Number(a[key]) || 0));
  renderIndexTable(data);
}}

document.getElementById('searchInput').addEventListener('input', filterAndSort);
document.getElementById('sortSelect').addEventListener('change', filterAndSort);

renderIndexTable(indexTableData);
renderSignalTable(signalData);
renderStockSignalTable(stockSignalData);
renderMetrics();
renderRotationChart();
</script>
</body>
</html>"""


def load_index_table() -> list[dict]:
    path = index_enriched_parquet_path()
    if not path.exists():
        return []
    df = pd.read_parquet(path)
    df = df.sort_values(["index_code", "trade_date"])
    latest = df.groupby("index_code").tail(1).copy()
    for c in ["pct_change", "position", "ma5", "ma20", "ma60", "adx"]:
        if c not in latest.columns:
            latest[c] = None
        else:
            latest[c] = pd.to_numeric(latest[c], errors="coerce")
    latest = latest.sort_values("pct_change", ascending=False, na_position="last")
    records = []
    for _, row in latest.iterrows():
        records.append({
            "index_code": str(row.get("index_code", "")),
            "index_name": str(row.get("index_name", "")),
            "close": _round(row.get("close")),
            "pct_change": _round(row.get("pct_change")),
            "position": int(row.get("position")) if pd.notna(row.get("position")) else "-",
            "ma5": _round(row.get("ma5")),
            "ma20": _round(row.get("ma20")),
            "ma60": _round(row.get("ma60")),
            "adx": _round(row.get("adx")),
        })
    return records


def _round(v):
    if pd.isna(v):
        return "-"
    return round(float(v), 2)


def load_signals() -> tuple[list[dict], dict]:
    sig_path = SIGNALS_DIR / "latest_index_signals.parquet"
    summary_path = SIGNALS_DIR / "latest_index_signals_summary.json"
    summary = read_json(summary_path)
    if not sig_path.exists():
        return [], summary
    df = pd.read_parquet(sig_path).sort_values(["strategy", "pct_change"], ascending=[True, False])
    records = []
    for _, row in df.iterrows():
        records.append({
            "trade_date": str(row.get("trade_date", "")),
            "index_code": str(row.get("index_code", "")),
            "index_name": str(row.get("index_name", "")),
            "close": _round(row.get("close")),
            "pct_change": _round(row.get("pct_change")),
            "strategy": str(row.get("strategy", "")),
        })
    return records, summary


def load_rotation() -> tuple[list[dict], dict]:
    port_path = BACKTEST_DIR / "index_rotation_portfolio.parquet"
    summary_path = SIGNALS_DIR / "index_rotation_summary.json"
    summary = read_json(summary_path)
    if not port_path.exists():
        return [], summary
    df = pd.read_parquet(port_path)
    if "date" not in df.columns:
        return [], summary
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    # 添加沪深300准势价格
    if "positions" in df.columns and isinstance(df["positions"].iloc[0], dict):
        # 如果 positions 字段是 dict，尝试提取 000300
        df["benchmark_value"] = 1000000
    else:
        df["benchmark_value"] = None
    records = []
    for _, row in df.iterrows():
        records.append({
            "date": row["date"],
            "portfolio_value": _round(row.get("portfolio_value")),
            "cash": _round(row.get("cash")),
            "benchmark_value": _round(row.get("benchmark_value")),
        })
    return records, summary


def load_stock_signals() -> list[dict]:
    path = SIGNALS_DIR / "latest_stock_signals.parquet"
    if not path.exists():
        return []
    df = pd.read_parquet(path)
    records = []
    for _, row in df.iterrows():
        records.append({
            "date": str(row.get("date", "")),
            "code": str(row.get("code", "")),
            "name": str(row.get("name", "")),
            "close": _round(row.get("close")),
            "pct_change": _round(row.get("pct_change")),
            "position": row.get("position") if pd.notna(row.get("position")) else "-",
            "signals": str(row.get("signals", "")),
            "signal_count": int(row.get("signal_count", 0)) if pd.notna(row.get("signal_count")) else 0,
            "data_source": str(row.get("data_source", "unknown")),
        })
    return records


def main():
    index_table = load_index_table()
    signal_data, index_summary = load_signals()
    rotation_data, rotation_summary = load_rotation()
    stock_signals = load_stock_signals()

    latest_date = index_summary.get("latest_date", datetime.now().strftime("%Y-%m-%d"))
    index_count = len(index_table)
    signal_count = len(signal_data)
    stock_signal_count = len(stock_signals)

    liquidity = get_latest_state()
    if liquidity.ok:
        liquidity_meta = f"市场流动性：TLR {liquidity.tlr:.2f}% {liquidity.tlr_zone} ｜ 状态 {liquidity.market_state} ｜ MACD {liquidity.macd_signal}"
    else:
        liquidity_meta = f"市场流动性：{liquidity.error}"

    liquidity_series = get_time_series(60)
    liquidity_state_json = json.dumps(liquidity.to_dict() if liquidity.ok else {"error": liquidity.error}, ensure_ascii=False)
    liquidity_series_json = json.dumps(liquidity_series, ensure_ascii=False)

    html = (
        TEMPL
        .replace("{{", "{")
        .replace("}}", "}")
        .replace("{latest_date}", latest_date)
        .replace("{index_count}", str(index_count))
        .replace("{signal_count}", str(signal_count))
        .replace("{stock_signal_count}", str(stock_signal_count))
        .replace("{liquidity_meta}", liquidity_meta)
        .replace("{index_table_json}", json.dumps(index_table, ensure_ascii=False, indent=2))
        .replace("{signal_json}", json.dumps(signal_data, ensure_ascii=False, indent=2))
        .replace("{stock_signal_json}", json.dumps(stock_signals, ensure_ascii=False, indent=2))
        .replace("{rotation_json}", json.dumps(rotation_data, ensure_ascii=False, indent=2))
        .replace("{rotation_summary_json}", json.dumps(rotation_summary, ensure_ascii=False, indent=2))
        .replace("{liquidity_state_json}", liquidity_state_json)
        .replace("{liquidity_series_json}", liquidity_series_json)
    )

    out_path = EXPORT_DIR / "cockpit_dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"[ok] 综合看板已生成: {out_path}")
    print(f"    最新日期: {latest_date}, 指数: {index_count}, 策略: {signal_count}, 自选股: {stock_signal_count}")


if __name__ == "__main__":
    main()
