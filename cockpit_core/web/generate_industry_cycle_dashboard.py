#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
行业基本面周期看板 —— 把 industry_fundamental_cycle.json 渲染成驾驶舱风格 HTML。

技术面看板（generate_index_dashboard.py）告诉你「为什么关注/回避某个指数」，
本看板告诉你「基本面上这个行业处于什么周期状态、怎么演变过来的」。

用法：
    cd ~/Desktop/TradeSystem_macOS20260119
    python3 cockpit_core/web/generate_industry_cycle_dashboard.py
    open data_lake/export/industry_cycle_dashboard.html

依赖：仅标准库 + 浏览器端 ECharts CDN。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cockpit_core.utils.paths import EXPORT_DIR, SIGNALS_DIR

CYCLE_JSON = SIGNALS_DIR / "industry_fundamental_cycle.json"

# 周期状态 → 颜色/图标
PHASE_STYLE = {
    "景气上行": {"color": "#137333", "icon": "🟢", "cls": "boom"},
    "反转向上": {"color": "#0b7285", "icon": "🔵", "cls": "recover"},
    "反转向下": {"color": "#b9770e", "icon": "🟠", "cls": "peaking"},
    "下行收缩": {"color": "#c0392b", "icon": "🔴", "cls": "down"},
    "走平": {"color": "#868e96", "icon": "⚪", "cls": "flat"},
    "数据不足": {"color": "#adb5bd", "icon": "❓", "cls": "na"},
}

SIGNAL_STYLE = {"正向": "✅", "警示": "⚠️", "观察": "👁"}


def load_data() -> dict:
    if not CYCLE_JSON.exists():
        print(f"[error] 找不到 {CYCLE_JSON}，请先运行 industry_fundamental_cycle.py --format json --with-index-map --out ...")
        raise SystemExit(2)
    return json.loads(CYCLE_JSON.read_text(encoding="utf-8"))


def main() -> None:
    data = load_data()
    sectors = data["sectors"]
    index_map = data["index_to_sector"]

    # ── 汇总统计 ──
    phase_counts: dict[str, int] = {}
    for r in sectors.values():
        ph = r["current"]["phase"]
        phase_counts[ph] = phase_counts.get(ph, 0) + 1

    # ── 指数维度行 ──
    index_rows = []
    for code, meta in index_map.items():
        name, sector = meta["index_name"], meta["sector"]
        r = sectors.get(sector)
        if r is None:
            continue
        cur = r["current"]
        ph = cur["phase"]
        style = PHASE_STYLE.get(ph, PHASE_STYLE["数据不足"])
        evo = " → ".join(f"{e['phase']}({e['start_year']}-{e['end_year']})" for e in r["evolution"])
        sigs = " ".join(
            f"<span class='sig'>{SIGNAL_STYLE.get(s['status'],'•')}{s['name']}<i>{s['detail']}</i></span>"
            for s in r["signals"]
        ) or "—"
        index_rows.append({
            "code": code, "name": name, "sector": sector,
            "phase": ph, "phase_label": cur["phase_label"],
            "icon": style["icon"], "color": style["color"], "cls": style["cls"],
            "evo": evo, "sigs": sigs,
            "margin": cur.get("margin"), "yoy": cur.get("yoy", {}),
        })

    # ── 行业维度（供图表）──
    sector_series = {}
    for sector, r in sectors.items():
        years = sorted(int(y) for y in r["annual"].keys())
        np_yoy = [None if r["annual"][str(y)].get("net_profit_yoy") is None
                  else round(r["annual"][str(y)]["net_profit_yoy"] * 100, 1) for y in years]
        phases = [r["annual"][str(y)].get("phase") for y in years]
        sector_series[sector] = {"years": years, "np_yoy": np_yoy, "phases": phases}

    latest_year = max((r["current"]["year"] for r in sectors.values()), default="")

    html = render_html(index_rows, phase_counts, sector_series, latest_year)
    out = EXPORT_DIR / "industry_cycle_dashboard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"[ok] 行业基本面周期看板已生成: {out}")
    print(f"[ok] 指数 {len(index_rows)} 个 / 行业 {len(sectors)} 个 / 数据截止 {latest_year}")


def render_html(index_rows, phase_counts, sector_series, latest_year) -> str:
    rows_json = json.dumps(index_rows, ensure_ascii=False)
    series_json = json.dumps(sector_series, ensure_ascii=False)
    counts_json = json.dumps(phase_counts, ensure_ascii=False)

    # 顶部状态条
    stat_cards = "".join(
        f'<div class="stat" style="--c:{PHASE_STYLE.get(k,PHASE_STYLE["数据不足"])["color"]}">'
        f'<span class="stat-n">{v}</span><span class="stat-l">{k}</span></div>'
        for k, v in sorted(phase_counts.items(), key=lambda x: -x[1])
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>行业基本面周期看板</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
<style>
  :root {{ --bg:#f4f6f9; --card:#fff; --text:#212529; --border:#dee2e6; --accent:#1f5fa8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); }}
  header {{ background:linear-gradient(90deg,#1f5fa8,#2563eb); color:#fff; padding:18px 28px; display:flex; justify-content:space-between; align-items:center; }}
  header h1 {{ margin:0; font-size:20px; }}
  header .meta {{ font-size:13px; opacity:.85; }}
  .stats {{ display:flex; gap:14px; padding:16px 28px; background:var(--card); border-bottom:1px solid var(--border); flex-wrap:wrap; }}
  .stat {{ display:flex; align-items:center; gap:8px; padding:8px 16px; border-radius:10px; background:color-mix(in srgb, var(--c) 12%, white); border:1px solid color-mix(in srgb, var(--c) 30%, white); }}
  .stat-n {{ font-size:22px; font-weight:700; color:var(--c); }}
  .stat-l {{ font-size:13px; color:#555; }}
  .container {{ padding:20px 28px; display:grid; grid-template-columns: 320px 1fr; gap:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; box-shadow:0 1px 2px rgba(0,0,0,.04); }}
  .filters {{ margin-bottom:12px; display:flex; gap:10px; }}
  input, select {{ padding:6px 10px; border:1px solid var(--border); border-radius:6px; font-size:13px; }}
  #table-wrap {{ max-height:70vh; overflow:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th,td {{ padding:8px 10px; text-align:left; border-bottom:1px solid var(--border); vertical-align:top; }}
  th {{ background:#f1f3f5; position:sticky; top:0; z-index:1; }}
  tr:hover {{ background:#f8f9fa; cursor:pointer; }}
  .idx-code {{ font-family:monospace; font-size:11px; color:#6c757d; }}
  .phase-badge {{ display:inline-block; padding:3px 10px; border-radius:12px; font-weight:600; color:#fff; white-space:nowrap; }}
  .evo {{ font-size:11.5px; color:#495057; line-height:1.5; }}
  .sig {{ display:inline-block; font-size:11px; background:#fff8e6; border:1px solid #f0d98c; border-radius:4px; padding:1px 5px; margin:1px; }}
  .sig i {{ font-style:normal; color:#8a6d3b; }}
  #chart {{ width:100%; height:70vh; }}
  .sector-tag {{ font-size:11px; color:#1f5fa8; background:#e8f0fe; padding:1px 6px; border-radius:4px; }}
</style>
</head>
<body>
<header>
  <h1>📡 行业基本面周期看板</h1>
  <div class="meta">数据截止 {latest_year} 年报 · 申万一级行业聚合 · 长沙服务器</div>
</header>

<div class="stats" id="stats">{stat_cards}</div>

<div class="container">
  <div class="card">
    <h3 style="margin-top:0">行业指数列表</h3>
    <div class="filters">
      <input type="text" id="search" placeholder="搜索指数/行业...">
      <select id="phaseFilter">
        <option value="">全部周期状态</option>
        <option>景气上行</option><option>反转向上</option><option>反转向下</option>
        <option>下行收缩</option><option>走平</option>
      </select>
    </div>
    <div id="table-wrap">
      <table id="idxTable">
        <thead><tr>
          <th>指数</th><th>周期状态</th><th>演变路径</th><th>信号</th>
        </tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h3 style="margin-top:0" id="chartTitle">行业净利润增速与周期（点击左侧选择）</h3>
    <div id="chart"></div>
  </div>
</div>

<script>
const ROWS = {rows_json};
const SERIES = {series_json};
const COUNTS = {counts_json};
const PHASE_COLOR = {json.dumps({k: v["color"] for k, v in PHASE_STYLE.items()}, ensure_ascii=False)};

const tbody = document.querySelector('#idxTable tbody');
const search = document.getElementById('search');
const phaseFilter = document.getElementById('phaseFilter');
const chartTitle = document.getElementById('chartTitle');
let selectedSector = null;

function renderRows() {{
  const kw = search.value.trim().toLowerCase();
  const pf = phaseFilter.value;
  const rows = ROWS.filter(r =>
    (!kw || r.name.toLowerCase().includes(kw) || r.sector.includes(kw) || r.code.includes(kw)) &&
    (!pf || r.phase === pf)
  );
  tbody.innerHTML = rows.map(r => `
    <tr data-sector="${{r.sector}}">
      <td><strong>${{r.name}}</strong><br><span class="idx-code">${{r.code}}</span> <span class="sector-tag">${{r.sector}}</span></td>
      <td><span class="phase-badge" style="background:${{r.color}}">${{r.icon}} ${{r.phase_label}}</span></td>
      <td class="evo">${{r.evo}}</td>
      <td>${{r.sigs}}</td>
    </tr>
  `).join('');
  tbody.querySelectorAll('tr').forEach(tr => tr.addEventListener('click', () => {{
    selectedSector = tr.dataset.sector;
    drawChart(selectedSector);
  }}));
}}
search.addEventListener('input', renderRows);
phaseFilter.addEventListener('change', renderRows);

const chart = echarts.init(document.getElementById('chart'));
function drawChart(sector) {{
  const s = SERIES[sector];
  if (!s) return;
  chartTitle.textContent = sector + ' · 行业净利润同比增速与周期（%）';
  const barData = s.np_yoy.map((v, i) => {{
    const ph = s.phases[i] || '走平';
    return {{ value: v, itemStyle: {{ color: PHASE_COLOR[ph] || '#adb5bd' }} }};
  }});
  chart.setOption({{
    tooltip: {{ trigger:'axis', formatter: p => {{
      const i = p[0].dataIndex;
      return s.years[i] + '年<br>净利增速: ' + (s.np_yoy[i]==null?'—':s.np_yoy[i]+'%') + '<br>周期: ' + (s.phases[i]||'—');
    }} }},
    grid: {{ left:'6%', right:'4%', top:'12%', bottom:'8%' }},
    xAxis: {{ type:'category', data: s.years.map(y=>y+'年') }},
    yAxis: {{ type:'value', name:'%', axisLabel:{{formatter:'{{value}}%'}} }},
    series: [{{
      type:'bar', data: barData, barMaxWidth: 34,
      markLine: {{ data:[{{ yAxis:0 }}], lineStyle:{{color:'#999',type:'dashed'}} }}
    }}]
  }}, true);
}}
window.addEventListener('resize', () => chart.resize());
renderRows();
if (ROWS.length) drawChart(ROWS[0].sector);
</script>
</body>
</html>"""


if __name__ == "__main__":
    main()
