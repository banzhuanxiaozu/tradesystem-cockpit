#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从数据湖生成统一投资驾驶舱 HTML 报告

包含：
- 市场概况（指数涨跌、POSITION、技术指标）
- 策略信号（6 个指数策略触发）
- 指数轮动回测结果（组合净值、最新持仓、交易记录）
- 自选股策略信号与 WorkBuddy 实时行情

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/web/generate_dashboard.py
    open data_lake/export/dashboard.html
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cockpit_core.utils.paths import (
    EXPORT_DIR, SIGNALS_DIR, BACKTEST_DIR, MONITOR_DIR, index_enriched_parquet_path
)
from cockpit_core.utils.io import read_json


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def load_index_data(path: Path, max_rows_per_index: int = 120) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.sort_values(["index_code", "trade_date"])
    df = df.groupby("index_code").tail(max_rows_per_index)
    return df.reset_index(drop=True)


def select_index_table(df: pd.DataFrame) -> list[dict]:
    latest = df.groupby("index_code").tail(1).copy()
    numeric_cols = ["pct_change", "position", "ma5", "ma20", "ma60", "adx"]
    for c in numeric_cols:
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
            "close": round(float(row.get("close", 0)), 2) if pd.notna(row.get("close")) else "-",
            "pct_change": round(float(row.get("pct_change", 0)), 2) if pd.notna(row.get("pct_change")) else "-",
            "position": int(row.get("position", 0)) if pd.notna(row.get("position")) else "-",
            "ma5": round(float(row.get("ma5", 0)), 2) if pd.notna(row.get("ma5")) else "-",
            "ma20": round(float(row.get("ma20", 0)), 2) if pd.notna(row.get("ma20")) else "-",
            "ma60": round(float(row.get("ma60", 0)), 2) if pd.notna(row.get("ma60")) else "-",
            "adx": round(float(row.get("adx", 0)), 2) if pd.notna(row.get("adx")) else "-",
        })
    return records


def load_index_signals() -> tuple[list[dict], dict]:
    sig_path = SIGNALS_DIR / "latest_index_signals.parquet"
    summary_path = SIGNALS_DIR / "latest_index_signals_summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    if not sig_path.exists():
        return [], summary
    df = pd.read_parquet(sig_path)
    df = df.sort_values(["strategy", "pct_change"], ascending=[True, False])
    records = []
    for _, row in df.iterrows():
        records.append({
            "trade_date": str(row.get("trade_date", "")),
            "index_code": str(row.get("index_code", "")),
            "index_name": str(row.get("index_name", "")),
            "close": round(float(row.get("close", 0)), 2) if pd.notna(row.get("close")) else "-",
            "pct_change": round(float(row.get("pct_change", 0)), 2) if pd.notna(row.get("pct_change")) else "-",
            "strategy": str(row.get("strategy", "")),
        })
    return records, summary


def load_rotation() -> dict:
    """加载指数轮动回测结果"""
    result = {
        "summary": read_json(SIGNALS_DIR / "index_rotation_summary.json"),
        "portfolio": [],
        "trades": [],
        "latest_holdings": [],
    }
    portfolio_path = BACKTEST_DIR / "index_rotation_portfolio.parquet"
    if portfolio_path.exists():
        df = pd.read_parquet(portfolio_path)
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        result["portfolio"] = df.to_dict("records")

    trades_path = BACKTEST_DIR / "index_rotation_trades.parquet"
    if trades_path.exists():
        df = pd.read_parquet(trades_path)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        result["trades"] = df.to_dict("records")

    summary = result["summary"]
    if summary and "latest_position" in summary:
        holdings = summary["latest_position"].get("holdings", {})
        for code, info in holdings.items():
            if isinstance(info, dict):
                result["latest_holdings"].append({
                    "code": code,
                    "name": info.get("name", ""),
                    "weight": round(info.get("weight", 0) * 100, 2),
                })
    return result


def load_stock_signals() -> tuple[list[dict], dict]:
    """加载股票策略信号"""
    sig_path = SIGNALS_DIR / "latest_stock_signals.parquet"
    summary_path = SIGNALS_DIR / "latest_stock_signals_summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    if not sig_path.exists():
        return [], summary
    df = pd.read_parquet(sig_path)
    records = []
    for _, row in df.iterrows():
        records.append({
            "date": str(row.get("date", "")),
            "code": str(row.get("code", "")),
            "name": str(row.get("name", "")),
            "close": round(float(row.get("close", 0)), 2) if pd.notna(row.get("close")) else "-",
            "current_price": round(float(row.get("current_price", 0)), 2) if pd.notna(row.get("current_price")) else "-",
            "cost_price": round(float(row.get("cost_price", 0)), 2) if pd.notna(row.get("cost_price")) else "-",
            "position": row.get("position", "-"),
            "signals": str(row.get("signals", "")),
            "signal_count": int(row.get("signal_count", 0)) if pd.notna(row.get("signal_count")) else 0,
            "pct_change": round(float(row.get("pct_change", 0)), 2) if pd.notna(row.get("pct_change")) else "-",
        })
    return records, summary


def load_realtime_quotes() -> list[dict]:
    """加载 WorkBuddy 实时行情"""
    path = MONITOR_DIR / "stock_realtime_quotes.parquet"
    if not path.exists():
        return []
    df = pd.read_parquet(path)
    records = []
    for _, row in df.iterrows():
        records.append({
            "code": str(row.get("code", "")),
            "name": str(row.get("name", "")),
            "price": round(float(row.get("price", 0)), 2) if pd.notna(row.get("price")) else "-",
            "change_percent": round(float(row.get("change_percent", 0)), 2) if pd.notna(row.get("change_percent")) else "-",
            "volume": row.get("volume", "-"),
            "amount": row.get("amount", "-"),
            "turnover_rate": row.get("turnover_rate", "-"),
            "pe_ratio": row.get("pe_ratio", "-"),
            "pb_ratio": row.get("pb_ratio", "-"),
            "total_market_cap": row.get("total_market_cap", "-"),
            "time": str(row.get("time", "")),
        })
    return records


# ---------------------------------------------------------------------------
# K 线与趋势
# ---------------------------------------------------------------------------
def prepare_index_kline(df: pd.DataFrame, index_code: str) -> dict:
    sub = df[df["index_code"] == index_code].sort_values("trade_date").tail(60)
    if sub.empty:
        return {}
    dates = sub["trade_date"].dt.strftime("%Y-%m-%d").tolist()
    kline = sub[["open", "close", "low", "high"]].values.tolist()
    ma5 = sub["ma5"].tolist() if "ma5" in sub.columns else []
    ma20 = sub["ma20"].tolist() if "ma20" in sub.columns else []
    ma60 = sub["ma60"].tolist() if "ma60" in sub.columns else []
    return {
        "dates": dates,
        "kline": kline,
        "ma5": ma5,
        "ma20": ma20,
        "ma60": ma60,
    }


# ---------------------------------------------------------------------------
# HTML 渲染
# ---------------------------------------------------------------------------
def render_html(payload: dict, latest_date: str) -> str:
    table_json = json.dumps(payload["index_table"], ensure_ascii=False, indent=2)
    signal_json = json.dumps(payload["index_signals"], ensure_ascii=False, indent=2)
    index_summary_json = json.dumps(payload["index_summary"], ensure_ascii=False, indent=2)
    rotation_json = json.dumps(payload["rotation"], ensure_ascii=False, indent=2)
    stock_json = json.dumps(payload["stock_signals"], ensure_ascii=False, indent=2)
    stock_summary_json = json.dumps(payload["stock_summary"], ensure_ascii=False, indent=2)
    quotes_json = json.dumps(payload["realtime_quotes"], ensure_ascii=False, indent=2)
    kline_json = json.dumps(payload["kline_data"], ensure_ascii=False, indent=2)

    strategy_counts = payload["index_summary"].get("signal_counts", {})
    count_bars = "".join(
        f'<div class="count-bar"><span class="count-name">{name}</span><span class="count-val">{cnt}</span></div>'
        for name, cnt in strategy_counts.items()
    )

    latest_holdings = payload["rotation"].get("latest_holdings", [])
    holdings_html = ""
    if latest_holdings:
        holdings_html = "<table><thead><tr><th>代码</th><th>名称</th><th>权重%</th></tr></thead><tbody>"
        for h in latest_holdings:
            holdings_html += f"<tr><td>{h['code']}</td><td>{h['name']}</td><td>{h['weight']}</td></tr>"
        holdings_html += "</tbody></table>"
    else:
        holdings_html = "<p>暂无轮动持仓数据</p>"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>统一投资驾驶舱</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
<style>
  :root {{ --bg: #f8f9fa; --card: #ffffff; --text: #212529; --border: #dee2e6; --accent: #2563eb; --bull: #d93025; --bear: #137333; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ background: var(--card); border-bottom: 1px solid var(--border); padding: 16px 24px; display: flex; justify-content: space-between; align-items: center; position: sticky; top: 0; z-index: 10; }}
  h1 {{ margin: 0; font-size: 20px; }}
  .meta {{ font-size: 13px; color: #6c757d; }}
  .container {{ padding: 20px 24px; display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
  .full {{ grid-column: 1 / -1; }}
  .chart {{ width: 100%; height: 420px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ text-align: left; background: #f1f3f5; position: sticky; top: 0; }}
  td:first-child, th:first-child {{ text-align: left; }}
  tr:hover {{ background: #f8f9fa; cursor: pointer; }}
  .positive {{ color: var(--bull); }}
  .negative {{ color: var(--bear); }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: 600; }}
  .badge-bull {{ background: #fce8e6; color: var(--bull); }}
  .badge-bear {{ background: #e6f4ea; color: var(--bear); }}
  .badge-neutral {{ background: #e8eaed; color: #5f6368; }}
  .table-wrap {{ max-height: 520px; overflow: auto; }}
  .filters {{ margin-bottom: 12px; display: flex; gap: 10px; }}
  input, select, button {{ padding: 6px 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 13px; }}
  button {{ background: var(--accent); color: white; border: none; cursor: pointer; }}
  button:hover {{ opacity: 0.9; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }}
  .tab {{ padding: 6px 14px; border-radius: 6px; cursor: pointer; background: #f1f3f5; border: 1px solid transparent; }}
  .tab.active {{ background: var(--accent); color: white; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .count-bar {{ display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid var(--border); font-size: 13px; }}
  .count-name {{ color: #5f6368; }}
  .count-val {{ font-weight: 700; color: var(--accent); }}
  .signal-strategy {{ display: inline-block; padding: 2px 8px; border-radius: 4px; background: #e8f0fe; color: var(--accent); font-size: 12px; font-weight: 600; }}
  .signal-tag {{ display: inline-block; padding: 2px 8px; border-radius: 4px; background: #e6f4ea; color: var(--bear); font-size: 12px; font-weight: 600; margin-right: 4px; }}
  .section-title {{ margin-top: 0; font-size: 16px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 12px; margin-bottom: 12px; }}
  .metric {{ background: #f8f9fa; padding: 10px; border-radius: 8px; text-align: center; }}
  .metric-label {{ font-size: 12px; color: #5f6368; }}
  .metric-value {{ font-size: 16px; font-weight: 700; color: var(--accent); }}
</style>
</head>
<body>
<header>
  <h1>📊 统一投资驾驶舱</h1>
  <div class="meta">最新数据日期：{latest_date} · 指数 {len(payload['index_table'])} 个 · 策略触发 {len(payload['index_signals'])} 个 · 自选股 {len(payload['stock_signals'])} 只</div>
</header>

<div class="container">
  <!-- 标签页 -->
  <div class="card full">
    <div class="tabs">
      <div class="tab active" data-panel="panel-market">市场概况</div>
      <div class="tab" data-panel="panel-signals">策略信号 ({len(payload['index_signals'])})</div>
      <div class="tab" data-panel="panel-rotation">指数轮动</div>
      <div class="tab" data-panel="panel-stocks">自选股信号 ({len(payload['stock_signals'])})</div>
      <div class="tab" data-panel="panel-monitor">实时盘中 ({len(payload['realtime_quotes'])})</div>
    </div>

    <!-- 市场概况 -->
    <div class="panel active" id="panel-market">
      <div class="filters">
        <input type="text" id="searchInput" placeholder="搜索指数名称/代码...">
        <select id="sortSelect">
          <option value="pct_change">按涨跌幅</option>
          <option value="position">按 POSITION</option>
          <option value="adx">按 ADX</option>
        </select>
      </div>
      <div class="table-wrap">
        <table id="indexTable">
          <thead><tr><th>指数名称</th><th>代码</th><th>收盘</th><th>涨跌幅%</th><th>POSITION</th><th>MA5</th><th>MA20</th><th>MA60</th><th>ADX</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <!-- 策略信号 -->
    <div class="panel" id="panel-signals">
      <div class="two-col">
        <div>
          <h3 class="section-title">策略触发统计</h3>
          {count_bars}
        </div>
        <div class="table-wrap">
          <table id="signalTable">
            <thead><tr><th>日期</th><th>策略</th><th>指数名称</th><th>代码</th><th>收盘</th><th>涨跌幅%</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- 指数轮动 -->
    <div class="panel" id="panel-rotation">
      <div class="two-col">
        <div>
          <h3 class="section-title">最新轮动持仓</h3>
          {holdings_html}
          <h3 class="section-title" style="margin-top:16px">回测指标</h3>
          <div id="rotationMetrics" class="metrics"></div>
        </div>
        <div>
          <h3 class="section-title">组合净值曲线</h3>
          <div id="rotationChart" class="chart"></div>
        </div>
      </div>
    </div>

    <!-- 自选股 -->
    <div class="panel" id="panel-stocks">
      <div class="table-wrap">
        <table id="stockTable">
          <thead><tr><th>日期</th><th>名称</th><th>代码</th><th>收盘</th><th>成本</th><th>仓位</th><th>涨跌幅%</th><th>触发策略</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <!-- 实时盘中 -->
    <div class="panel" id="panel-monitor">
      <div class="table-wrap">
        <table id="quoteTable">
          <thead><tr><th>时间</th><th>名称</th><th>代码</th><th>当前价</th><th>涨跌幅%</th><th>成交量</th><th>换手率</th><th>市盈率</th><th>总市值</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="card">
    <h3 class="section-title">指数 K 线</h3>
    <div id="klineChart" class="chart"></div>
  </div>
  <div class="card">
    <h3 class="section-title">趋势比较</h3>
    <div id="trendChart" class="chart"></div>
  </div>
</div>

<script>
const tableData = {table_json};
const signalData = {signal_json};
const indexSummary = {index_summary_json};
const rotationData = {rotation_json};
const stockData = {stock_json};
const stockSummary = {stock_summary_json};
const quoteData = {quotes_json};
const klineData = {kline_json};

const tbody = document.querySelector('#indexTable tbody');
const signalTbody = document.querySelector('#signalTable tbody');
const stockTbody = document.querySelector('#stockTable tbody');
const quoteTbody = document.querySelector('#quoteTable tbody');
const searchInput = document.getElementById('searchInput');
const sortSelect = document.getElementById('sortSelect');
const tabs = document.querySelectorAll('.tab');
const panels = document.querySelectorAll('.panel');

let selectedCode = tableData.length > 0 ? tableData[0].index_code : '';

// 标签切换
tabs.forEach(tab => {{
  tab.addEventListener('click', () => {{
    tabs.forEach(t => t.classList.remove('active'));
    panels.forEach(p => p.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById(tab.dataset.panel).classList.add('active');
    if (tab.dataset.panel === 'panel-rotation') {{
      rotationChart.resize();
    }}
  }});
}});

function getBadgeCls(position) {{
  const p = Number(position);
  if (p > 50) return 'badge-bull';
  if (p < 50) return 'badge-bear';
  return 'badge-neutral';
}}

function renderTable(data) {{
  tbody.innerHTML = data.map(row => `
    <tr data-code="${{row.index_code}}">
      <td><strong>${{row.index_name}}</strong></td>
      <td>${{row.index_code}}</td>
      <td>${{row.close}}</td>
      <td class="${{row.pct_change > 0 ? 'positive' : 'negative'}}">${{row.pct_change}}%</td>
      <td><span class="badge ${{getBadgeCls(row.position)}}">${{row.position}}</span></td>
      <td>${{row.ma5}}</td>
      <td>${{row.ma20}}</td>
      <td>${{row.ma60}}</td>
      <td>${{row.adx}}</td>
    </tr>
  `).join('');
  tbody.querySelectorAll('tr').forEach(tr => {{
    tr.addEventListener('click', () => {{
      selectedCode = tr.dataset.code;
      updateCharts(selectedCode);
    }});
  }});
}}

function renderSignals(data) {{
  signalTbody.innerHTML = data.map(row => `
    <tr data-code="${{row.index_code}}">
      <td>${{row.trade_date}}</td>
      <td><span class="signal-strategy">${{row.strategy}}</span></td>
      <td><strong>${{row.index_name}}</strong></td>
      <td>${{row.index_code}}</td>
      <td>${{row.close}}</td>
      <td class="${{row.pct_change > 0 ? 'positive' : 'negative'}}">${{row.pct_change}}%</td>
    </tr>
  `).join('');
}}

function renderStocks(data) {{
  stockTbody.innerHTML = data.map(row => {{
    const tags = row.signals ? row.signals.split(',').map(s => `<span class="signal-tag">${{s}}</span>`).join('') : '-';
    return `<tr><td>${{row.date}}</td><td><strong>${{row.name}}</strong></td><td>${{row.code}}</td><td>${{row.close}}</td><td>${{row.cost_price}}</td><td>${{row.position}}</td><td class="${{row.pct_change > 0 ? 'positive' : 'negative'}}">${{row.pct_change}}%</td><td>${{tags}}</td></tr>`;
  }}).join('');
}}

function renderQuotes(data) {{
  quoteTbody.innerHTML = data.map(row => `
    <tr><td>${{row.time}}</td><td><strong>${{row.name}}</strong></td><td>${{row.code}}</td><td>${{row.price}}</td><td class="${{row.change_percent > 0 ? 'positive' : 'negative'}}">${{row.change_percent}}%</td><td>${{row.volume}}</td><td>${{row.turnover_rate}}</td><td>${{row.pe_ratio}}</td><td>${{row.total_market_cap}}</td></tr>
  `).join('');
}}

function renderRotationMetrics() {{
  const summary = rotationData.summary || {{}};
  const metrics = summary.metrics || {{}};
  const container = document.getElementById('rotationMetrics');
  const pairs = [
    ['总收益率%', metrics.total_return ? (metrics.total_return * 100).toFixed(2) : '-'],
    ['年化收益%', metrics.annualized_return ? (metrics.annualized_return * 100).toFixed(2) : '-'],
    ['最大回撤%', metrics.max_drawdown ? (metrics.max_drawdown * 100).toFixed(2) : '-'],
    ['波动率%', metrics.volatility ? (metrics.volatility * 100).toFixed(2) : '-'],
    ['复权比', metrics.recovery_ratio ? metrics.recovery_ratio.toFixed(2) : '-'],
    ['轮动次数', metrics.trade_count || '-'],
  ];
  container.innerHTML = pairs.map(p => `<div class="metric"><div class="metric-label">${{p[0]}}</div><div class="metric-value">${{p[1]}}</div></div>`).join('');
}}

function renderRotationChart() {{
  const portfolio = rotationData.portfolio || [];
  const dates = portfolio.map(p => p.date);
  const values = portfolio.map(p => p.portfolio_value);
  rotationChart.setOption({{
    tooltip: {{ trigger: 'axis' }},
    grid: {{ left: '8%', right: '8%', bottom: '15%' }},
    xAxis: {{ type: 'category', data: dates, axisLabel: {{ rotate: 45 }} }},
    yAxis: {{ type: 'value', scale: true }},
    dataZoom: [{{ type: 'inside' }}, {{ type: 'slider' }}],
    series: [{{ type: 'line', data: values, smooth: true, lineStyle: {{ width: 2 }}, areaStyle: {{ opacity: 0.1 }} }}]
  }});
}}

function filterAndSort() {{
  const kw = searchInput.value.trim().toLowerCase();
  const sortKey = sortSelect.value;
  let data = tableData.filter(r => r.index_name.toLowerCase().includes(kw) || r.index_code.toLowerCase().includes(kw));
  data.sort((a, b) => (Number(b[sortKey]) || 0) - (Number(a[sortKey]) || 0));
  renderTable(data);
}}

searchInput.addEventListener('input', filterAndSort);
sortSelect.addEventListener('change', filterAndSort);

function updateCharts(code) {{
  const d = klineData[code] || {{ dates: [], kline: [], ma5: [], ma20: [], ma60: [] }};
  const dates = d.dates;
  klineChart.setOption({{
    title: {{ text: code + ' 日K', left: 'center', textStyle: {{ fontSize: 14 }} }},
    tooltip: {{ trigger: 'axis' }},
    grid: {{ left: '8%', right: '8%', bottom: '15%' }},
    xAxis: {{ type: 'category', data: dates, axisLabel: {{ rotate: 45 }} }},
    yAxis: {{ type: 'value', scale: true }},
    dataZoom: [{{ type: 'inside' }}, {{ type: 'slider' }}],
    series: [
      {{ type: 'candlestick', data: d.kline, itemStyle: {{ color: '#d93025', color0: '#137333', borderColor: '#d93025', borderColor0: '#137333' }} }},
      {{ type: 'line', name: 'MA5', data: d.ma5, smooth: true, showSymbol: false, lineStyle: {{ width: 1 }} }},
      {{ type: 'line', name: 'MA20', data: d.ma20, smooth: true, showSymbol: false, lineStyle: {{ width: 1.5 }} }},
      {{ type: 'line', name: 'MA60', data: d.ma60, smooth: true, showSymbol: false, lineStyle: {{ width: 1.5 }} }}
    ]
  }}, true);

  trendChart.setOption({{
    title: {{ text: '收盘价走势', left: 'center', textStyle: {{ fontSize: 14 }} }},
    tooltip: {{ trigger: 'axis' }},
    grid: {{ left: '8%', right: '8%', bottom: '12%' }},
    xAxis: {{ type: 'category', data: dates }},
    yAxis: {{ type: 'value', scale: true }},
    series: [{{ type: 'line', name: '收盘', data: d.kline.map(k => k[1]), smooth: true, lineStyle: {{ width: 2 }} }}]
  }}, true);
}}

const klineChart = echarts.init(document.getElementById('klineChart'));
const trendChart = echarts.init(document.getElementById('trendChart'));
const rotationChart = echarts.init(document.getElementById('rotationChart'));
window.addEventListener('resize', () => {{ klineChart.resize(); trendChart.resize(); rotationChart.resize(); }});

filterAndSort();
renderSignals(signalData);
renderStocks(stockData);
renderQuotes(quoteData);
renderRotationMetrics();
renderRotationChart();
updateCharts(selectedCode);
</script>
</body>
</html>"""
    return html


def main():
    path = index_enriched_parquet_path()
    if not path.exists():
        print(f"[error] 找不到数据文件: {path}")
        return

    print(f"[读取] {path}")
    df = load_index_data(path)
    latest_date = df["trade_date"].max().strftime("%Y-%m-%d")
    print(f"[数据] 最新日期: {latest_date}, 指数数量: {df['index_code'].nunique()}")

    index_signals, index_summary = load_index_signals()
    rotation = load_rotation()
    stock_signals, stock_summary = load_stock_signals()
    realtime_quotes = load_realtime_quotes()

    kline_data = {}
    for code in df["index_code"].unique()[:30]:
        kline_data[str(code)] = prepare_index_kline(df, code)

    payload = {
        "index_table": select_index_table(df),
        "index_signals": index_signals,
        "index_summary": index_summary,
        "rotation": rotation,
        "stock_signals": stock_signals,
        "stock_summary": stock_summary,
        "realtime_quotes": realtime_quotes,
        "kline_data": kline_data,
    }

    html = render_html(payload, latest_date)
    out_path = EXPORT_DIR / "dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"[ok] 统一投资驾驶舱已生成: {out_path}")


if __name__ == "__main__":
    main()
