#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从数据湖生成指数观察 HTML 报告，纯 HTML + ECharts，无需额外 Python Web 框架。

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/web/generate_index_dashboard.py
    open data_lake/export/index_dashboard.html
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cockpit_core.utils.paths import EXPORT_DIR, SIGNALS_DIR, index_enriched_parquet_path


def load_latest_data(path: Path, max_rows_per_index: int = 120) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.sort_values(["index_code", "trade_date"])
    df = df.groupby("index_code").tail(max_rows_per_index)
    return df.reset_index(drop=True)


def load_fundamental_state() -> dict:
    """加载基本面周期状态（generate_index_fundamental_state.py 输出）。"""
    path = SIGNALS_DIR / "index_fundamental_state.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("indices", {})


def select_index_table(df: pd.DataFrame, fund_state: dict | None = None) -> list[dict]:
    """生成指数概况表格数据。"""
    fund_state = fund_state or {}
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
        code = str(row.get("index_code", ""))
        fs = fund_state.get(code, {})
        records.append({
            "index_code": code,
            "index_name": str(row.get("index_name", "")),
            "close": round(float(row.get("close", 0)), 2) if pd.notna(row.get("close")) else "-",
            "pct_change": round(float(row.get("pct_change", 0)), 2) if pd.notna(row.get("pct_change")) else "-",
            "position": int(row.get("position", 0)) if pd.notna(row.get("position")) else "-",
            "ma5": round(float(row.get("ma5", 0)), 2) if pd.notna(row.get("ma5")) else "-",
            "ma20": round(float(row.get("ma20", 0)), 2) if pd.notna(row.get("ma20")) else "-",
            "ma60": round(float(row.get("ma60", 0)), 2) if pd.notna(row.get("ma60")) else "-",
            "adx": round(float(row.get("adx", 0)), 2) if pd.notna(row.get("adx")) else "-",
            "fund_stage": fs.get("stage", ""),
            "fund_color": fs.get("color", "#adb5bd"),
            "fund_journey": fs.get("journey", ""),
        })
    return records


def load_signals() -> tuple[list[dict], dict]:
    """加载策略信号和汇总。"""
    sig_path = SIGNALS_DIR / "latest_index_signals.parquet"
    summary_path = SIGNALS_DIR / "latest_index_signals_summary.json"
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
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


def prepare_kline_data(df: pd.DataFrame, index_code: str) -> dict:
    """为 ECharts 准备单个指数的 K 线和 MA 数据。"""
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


def render_html(table_data: list[dict], signal_data: list[dict], summary: dict, kline_data: dict, latest_date: str) -> str:
    table_json = json.dumps(table_data, ensure_ascii=False, indent=2)
    signal_json = json.dumps(signal_data, ensure_ascii=False, indent=2)
    summary_json = json.dumps(summary, ensure_ascii=False, indent=2)
    kline_json = json.dumps(kline_data, ensure_ascii=False, indent=2)
    strategy_counts = summary.get("signal_counts", {})
    count_bars = "".join(
        f'<div class="count-bar"><span class="count-name">{name}</span><span class="count-val">{cnt}</span></div>'
        for name, cnt in strategy_counts.items()
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>指数观察看板</title>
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
  #table-wrap, #signal-wrap {{ max-height: 520px; overflow: auto; }}
  .filters {{ margin-bottom: 12px; display: flex; gap: 10px; }}
  input, select, button {{ padding: 6px 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 13px; }}
  button {{ background: var(--accent); color: white; border: none; cursor: pointer; }}
  button:hover {{ opacity: 0.9; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 12px; }}
  .tab {{ padding: 6px 14px; border-radius: 6px; cursor: pointer; background: #f1f3f5; border: 1px solid transparent; }}
  .tab.active {{ background: var(--accent); color: white; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .count-bar {{ display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid var(--border); font-size: 13px; }}
  .count-name {{ color: #5f6368; }}
  .count-val {{ font-weight: 700; color: var(--accent); }}
  .signal-strategy {{ display: inline-block; padding: 2px 8px; border-radius: 4px; background: #e8f0fe; color: var(--accent); font-size: 12px; font-weight: 600; }}
</style>
</head>
<body>
<header>
  <h1>📊 指数观察看板</h1>
  <div class="meta">最新数据日期：{latest_date} · 共 {len(table_data)} 个指数 · {len(signal_data)} 个策略触发</div>
</header>

<div class="container">
  <!-- 标准签切换 -->
  <div class="card full">
    <div class="tabs">
      <div class="tab active" data-panel="panel-market">市场概况</div>
      <div class="tab" data-panel="panel-signals">策略信号 ({len(signal_data)})</div>
    </div>

    <!-- 市场概况面板 -->
    <div class="panel active" id="panel-market">
      <div class="filters">
        <input type="text" id="searchInput" placeholder="搜索指数名称/代码...">
        <select id="sortSelect">
          <option value="pct_change">按涨跌幅</option>
          <option value="position">按 POSITION</option>
          <option value="adx">按 ADX</option>
        </select>
      </div>
      <div id="table-wrap">
        <table id="indexTable">
          <thead>
            <tr>
              <th>指数名称</th>
              <th>代码</th>
              <th>收盘</th>
              <th>涨跌幅%</th>
              <th>POSITION</th>
              <th>MA5</th>
              <th>MA20</th>
              <th>MA60</th>
              <th>ADX</th>
              <th>基本面</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <!-- 策略信号面板 -->
    <div class="panel" id="panel-signals">
      <div style="display: grid; grid-template-columns: 220px 1fr; gap: 16px;">
        <div>
          <h3 style="margin-top:0">策略触发统计</h3>
          {count_bars}
        </div>
        <div id="signal-wrap">
          <table id="signalTable">
            <thead>
              <tr>
                <th>日期</th>
                <th>策略</th>
                <th>指数名称</th>
                <th>代码</th>
                <th>收盘</th>
                <th>涨跌幅%</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <div class="card">
    <h3 style="margin-top:0">指数 K 线</h3>
    <div id="klineChart" class="chart"></div>
  </div>
  <div class="card">
    <h3 style="margin-top:0">趋势比较</h3>
    <div id="trendChart" class="chart"></div>
  </div>
</div>

<script>
const tableData = {table_json};
const signalData = {signal_json};
const summaryData = {summary_json};
const klineData = {kline_json};

const tbody = document.querySelector('#indexTable tbody');
const signalTbody = document.querySelector('#signalTable tbody');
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
    if (tab.dataset.panel === 'panel-signals') {{
      klineChart.resize();
      trendChart.resize();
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
      <td><span class="badge" style="background:${{row.fund_color || '#adb5bd'}}" title="${{row.fund_journey}}">${{row.fund_stage || '—'}}</span></td>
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
  signalTbody.querySelectorAll('tr').forEach(tr => {{
    tr.addEventListener('click', () => {{
      selectedCode = tr.dataset.code;
      updateCharts(selectedCode);
      tabs.forEach(t => t.classList.remove('active'));
      panels.forEach(p => p.classList.remove('active'));
      document.querySelector('[data-panel="panel-market"]').classList.add('active');
      document.getElementById('panel-market').classList.add('active');
    }});
  }});
}}

function filterAndSort() {{
  const kw = searchInput.value.trim().toLowerCase();
  const sortKey = sortSelect.value;
  let data = tableData.filter(r =>
    r.index_name.toLowerCase().includes(kw) || r.index_code.toLowerCase().includes(kw)
  );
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
    series: [
      {{ type: 'line', name: '收盘', data: d.kline.map(k => k[1]), smooth: true, lineStyle: {{ width: 2 }} }}
    ]
  }}, true);
}}

const klineChart = echarts.init(document.getElementById('klineChart'));
const trendChart = echarts.init(document.getElementById('trendChart'));
window.addEventListener('resize', () => {{ klineChart.resize(); trendChart.resize(); }});

filterAndSort();
renderSignals(signalData);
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
    df = load_latest_data(path)
    latest_date = df["trade_date"].max().strftime("%Y-%m-%d")
    print(f"[数据] 最新日期: {latest_date}, 指数数量: {df['index_code'].nunique()}")

    table_data = select_index_table(df, load_fundamental_state())
    signal_data, summary = load_signals()
    kline_data = {}
    for code in df["index_code"].unique()[:30]:
        kline_data[str(code)] = prepare_kline_data(df, code)

    html = render_html(table_data, signal_data, summary, kline_data, latest_date)
    out_path = EXPORT_DIR / "index_dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"[ok] 看板已生成: {out_path}")


if __name__ == "__main__":
    main()
