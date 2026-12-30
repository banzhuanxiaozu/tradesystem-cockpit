#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
行业周期总览页 —— 左列行业核心矛盾，点进去看五维图 + 深度报告。

数据来源：
  - 核心矛盾/一句话判断：industry_deep_reports/*.md（深度报告）
  - 五维时间序列：industry_fundamental_cycle.run()（ECharts 图）
  - 深度报告全文：industry_deep_reports/*.md

用法：
  python3 cockpit_core/web/generate_industry_overview.py
  open data_lake/export/industry_overview.html
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cockpit_core" / "pipeline"))

from cockpit_core.utils.paths import EXPORT_DIR           # noqa: E402
from industry_fundamental_cycle import run as run_cycle, get_sectors, SECTOR_STD  # noqa: E402

_level = "sw1" if SECTOR_STD == "申万一级" else "sw2"
REPORTS_DIR = EXPORT_DIR / f"industry_deep_reports_{_level}"

STAGE_COLOR = {"反转向上": "#0b7285", "扩张": "#137333", "见顶": "#b9770e",
               "见顶回落": "#b9770e", "下行": "#c0392b"}


def extract_from_report(sector: str) -> dict:
    path = REPORTS_DIR / f"{sector}_深度分析.md"
    if not path.exists():
        return {"sentence": "", "contradiction": "", "stage": ""}
    md = path.read_text(encoding="utf-8")
    sentence = re.search(r"\*\*一句话判断\*\*：(.*)", md)
    contradiction = re.search(r"\*\*核心矛盾\*\*：(.*)", md)
    stage = ""
    if sentence:
        m = re.search(r"当前处于(反转向上|扩张|见顶回落|下行)", sentence.group(1))
        if m:
            stage = m.group(1)
    return {
        "sentence": sentence.group(1) if sentence else "",
        "contradiction": contradiction.group(1) if contradiction else "",
        "stage": stage,
    }


def md_to_html(md: str) -> str:
    """markdown → 简洁 HTML（支持标题/表格/列表/加粗/引用）。"""
    lines = md.split("\n")
    out = []
    in_table = False
    for line in lines:
        s = line.rstrip()
        # 加粗
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        if s.startswith("| "):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not in_table:
                out.append("<table>")
                in_table = True
                out.append("<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cells) + "</tr>")
            elif all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            else:
                out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
        else:
            if in_table:
                out.append("</table>")
                in_table = False
            if s.startswith("# "):
                out.append(f"<h1>{html.escape(s[2:])}</h1>")
            elif s.startswith("## "):
                out.append(f"<h2>{html.escape(s[3:])}</h2>")
            elif s.startswith("> "):
                out.append(f"<p class='note'>{html.escape(s[2:])}</p>")
            elif s.startswith("- "):
                out.append(f"<div class='item'>{html.escape(s[2:])}</div>")
            elif s == "":
                out.append("")
            else:
                out.append(f"<p>{html.escape(s)}</p>")
    if in_table:
        out.append("</table>")
    return "\n".join(out)


def main() -> None:
    print("[取数] 五维序列 → changsha ...", file=sys.stderr)
    sectors = get_sectors()
    results = run_cycle(sectors, list(range(2015, 2026)))

    # 左侧列表 + 右侧详情数据
    items = []
    series_data = {}
    reports_html = {}
    for s in sorted(sectors):
        info = extract_from_report(s)
        stage = info["stage"]
        color = STAGE_COLOR.get(stage, "#868e96")
        items.append({
            "sector": s, "stage": stage, "color": color,
            "contradiction": info["contradiction"],
        })
        series_data[s] = results.get(s, {}).get("series", {})
        rp = REPORTS_DIR / f"{s}_深度分析.md"
        reports_html[s] = md_to_html(rp.read_text(encoding="utf-8")) if rp.exists() else ""

    items_json = json.dumps(items, ensure_ascii=False)
    series_json = json.dumps(series_data, ensure_ascii=False)
    reports_json = json.dumps(reports_html, ensure_ascii=False)

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>行业基本面周期总览</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
<style>
*{{box-sizing:border-box}}
body{{margin:0;font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;background:#f4f6f9;color:#212529;display:flex;height:100vh}}
#sidebar{{width:380px;min-width:380px;background:#fff;border-right:1px solid #dee2e6;overflow-y:auto;padding:0}}
.side-head{{position:sticky;top:0;background:#1f5fa8;color:#fff;padding:16px 20px;z-index:2}}
.side-head h1{{margin:0;font-size:18px}}
.side-head p{{margin:4px 0 0;font-size:12px;opacity:.85}}
.item-card{{padding:14px 20px;border-bottom:1px solid #f1f3f5;cursor:pointer;transition:background .15s}}
.item-card:hover{{background:#f8f9fa}}
.item-card.active{{background:#e8f0fe;border-left:4px solid #1f5fa8}}
.item-top{{display:flex;align-items:center;gap:8px;margin-bottom:6px}}
.item-name{{font-weight:700;font-size:15px}}
.badge{{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:600;color:#fff}}
.item-contra{{font-size:12.5px;color:#495057;line-height:1.5}}
#main{{flex:1;overflow-y:auto;padding:24px 28px}}
#chart{{width:100%;height:360px;background:#fff;border:1px solid #dee2e6;border-radius:12px;margin-bottom:20px}}
.report{{background:#fff;border:1px solid #dee2e6;border-radius:12px;padding:22px 26px}}
.report h1{{font-size:19px;color:#1f5fa8;margin:0 0 12px}}
.report h2{{font-size:16px;color:#1f5fa8;border-left:4px solid #1f5fa8;padding-left:10px;margin:20px 0 10px}}
.report table{{border-collapse:collapse;width:100%;font-size:12.5px;margin:10px 0}}
.report th,.report td{{border:1px solid #dee2e6;padding:6px 9px;text-align:left}}
.report th{{background:#f1f3f5;white-space:nowrap}}
.report tr:nth-child(even){{background:#fafbfc}}
.report .item{{font-size:13.5px;margin:6px 0;line-height:1.7}}
.report .note{{color:#6c757d;font-size:12.5px;background:#f8f9fa;padding:8px 12px;border-radius:6px}}
.report p{{font-size:13.5px;line-height:1.7}}
.report b{{color:#c0392b}}
</style></head>
<body>
<div id="sidebar">
  <div class="side-head"><h1>行业基本面周期总览</h1><p>数据截至最新财报季 · 点击行业看详情</p></div>
  <div id="list"></div>
</div>
<div id="main">
  <div id="chart"></div>
  <div class="report" id="report"></div>
</div>
<script>
const ITEMS = {items_json};
const SERIES = {series_json};
const REPORTS = {reports_json};
const list = document.getElementById('list');
const chart = echarts.init(document.getElementById('chart'));
const reportEl = document.getElementById('report');
let active = null;

list.innerHTML = ITEMS.map((it, i) => `
  <div class="item-card" data-idx="${{i}}">
    <div class="item-top"><span class="item-name">${{it.sector}}</span>
    <span class="badge" style="background:${{it.color}}">${{it.stage || '—'}}</span></div>
    <div class="item-contra">${{it.contradiction}}</div>
  </div>`).join('');

function show(idx) {{
  const it = ITEMS[idx];
  document.querySelectorAll('.item-card').forEach((c,i)=>c.classList.toggle('active', i===idx));
  // 图
  const s = SERIES[it.sector] || {{years:[],rev_yoy:[],margin:[],debt_yoy:[],inv_yoy:[],capex_int:[]}};
  const tp = [];
  (s.stage||[]).forEach((st,i)=>{{
    if(st.startsWith('反转向上')) tp.push({{coord:[s.years[i],s.rev_yoy[i]],name:'反转',itemStyle:{{color:'#0b7285'}}}});
    if(st.startsWith('见顶')) tp.push({{coord:[s.years[i],s.rev_yoy[i]],name:'见顶',itemStyle:{{color:'#b9770e'}}}});
  }});
  chart.setOption({{
    title:{{text:it.sector+' · 五维周期演变',left:'center',textStyle:{{fontSize:15}}}},
    tooltip:{{trigger:'axis',valueFormatter:v=>v==null?'—':v+'%'}},
    legend:{{top:28,textStyle:{{fontSize:11}}}},
    grid:{{left:'5%',right:'4%',top:'20%',bottom:'8%'}},
    xAxis:{{type:'category',data:s.years||[],axisLabel:{{rotate:45,fontSize:10}}}},
    yAxis:{{type:'value',name:'%',axisLabel:{{formatter:'{{value}}%'}}}},
    series:[
      {{name:'景气度(营收增速)',type:'line',data:s.rev_yoy,smooth:true,lineStyle:{{width:2.5,color:'#1f5fa8'}},markPoint:{{data:tp,symbolSize:40,label:{{fontSize:9}}}}}},
      {{name:'资本回报(净利率)',type:'line',data:s.margin,smooth:true,lineStyle:{{width:1.5,color:'#1e8449'}}}},
      {{name:'债务(有息负债增速)',type:'line',data:s.debt_yoy,smooth:true,lineStyle:{{width:1.5,color:'#c0392b'}}}},
      {{name:'库存(存货增速)',type:'line',data:s.inv_yoy,smooth:true,lineStyle:{{width:1.5,color:'#b9770e',type:'dashed'}}}},
      {{name:'资本开支(capex/营收)',type:'line',data:s.capex_int,smooth:true,lineStyle:{{width:1.5,color:'#6c757d'}}}}
    ]
  }}, true);
  // 报告
  reportEl.innerHTML = REPORTS[it.sector] || '<p>暂无报告</p>';
}}
list.addEventListener('click', e => {{
  const card = e.target.closest('.item-card');
  if(card) show(+card.dataset.idx);
}});
window.addEventListener('resize', ()=>chart.resize());
show(0);
</script>
</body></html>"""

    out = EXPORT_DIR / "industry_overview.html"
    out.write_text(doc, encoding="utf-8")
    print(f"[ok] 总览页已生成: {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
