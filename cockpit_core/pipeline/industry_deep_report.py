#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
行业财务深度报告 —— 用财务分析 Skill 全套引擎，对单个申万一级行业出「沪电 demo 级」完整报告。

不仅跑引擎（增量核算/逐年核查/分阶段/10信号/周期分层），更关键的是把引擎输出
翻译成「有判断、有证据、有解读」的叙事（核算结论、读法、阶段关键证据、带数字情景）。

用法：
  python3 industry_deep_report.py 钢铁
  python3 industry_deep_report.py 电子 --years 2015-2025
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SKILL_BASE = Path(os.environ.get(
    "FINANCIAL_SKILL_BASE",
    "/Users/xuefengyuan/Downloads/财务分析Skill对外发布_20260814_v3/financial-analysis-skills",
))
sys.path.insert(0, str(SKILL_BASE / "financial-delta-analysis" / "scripts"))
sys.path.insert(0, str(SKILL_BASE / "financial-delta-analysis" / "scripts" / "lib"))
sys.path.insert(0, str(SKILL_BASE / "financial-signal-analysis" / "scripts"))

from lib import delta_engine                                   # noqa: E402
from scan_company import scan_self, compute_yoy_delta          # noqa: E402
from phase_analysis import detect_phases                       # noqa: E402
from signal_engine import build_engine, summarize, _RULE_EXPOSES, _COHORT_ID  # noqa: E402

SSH_HOST = os.environ.get("PROFETO_SSH_HOST", "changsha")
SSH_PORT = os.environ.get("PROFETO_SSH_PORT", "20002")
PG_USER = os.environ.get("PROFETO_PG_USER", "kgvalue")
PG_DB = os.environ.get("PROFETO_PG_DB", "profeto_cleaned")

ACCOUNTS = [
    "货币资金", "交易性金融资产", "应收票据", "应收账款", "预付款项",
    "其他应收款", "存货", "长期股权投资", "固定资产", "在建工程",
    "无形资产", "商誉", "资产总计",
    "短期借款", "应付票据", "应付账款", "合同负债", "长期借款",
    "应付债券", "一年内到期的非流动负债", "租赁负债", "负债合计",
    "实收资本(或股本)", "资本公积", "盈余公积", "未分配利润", "少数股东权益", "所有者权益合计",
    "营业总收入", "营业收入", "营业成本", "营业利润", "净利润",
    "归属于母公司所有者的净利润", "销售费用", "管理费用", "财务费用", "研发费用",
    "经营活动产生的现金流量净额", "投资活动产生的现金流量净额",
    "筹资活动产生的现金流量净额",
    "购建固定资产、无形资产和其他长期资产支付的现金",
    "销售商品、提供劳务收到的现金", "购买商品、接受劳务支付的现金",
    "取得借款收到的现金", "偿还债务支付的现金",
    "分配股利、利润或偿付利息支付的现金", "支付给职工以及为职工支付的现金",
]

SW_L1 = [
    "农林牧渔", "基础化工", "钢铁", "有色金属", "电子", "家用电器",
    "食品饮料", "纺织服饰", "轻工制造", "医药生物", "公用事业", "交通运输",
    "房地产", "商贸零售", "社会服务", "综合", "建筑材料", "建筑装饰",
    "电力设备", "国防军工", "计算机", "传媒", "通信", "银行",
    "非银金融", "汽车", "机械设备", "煤炭", "石油石化", "环保", "美容护理",
]

# 行业口径：默认申万二级
SECTOR_STD = os.environ.get("SECTOR_STD", "申万二级")

# 金融行业（二级）：杠杆/库存/资本开支维度不适用
FINANCIAL_SW2 = {"国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ", "证券Ⅱ", "保险Ⅱ", "多元金融"}


def get_sectors(min_companies: int = 10) -> list[str]:
    """获取当前口径下的行业列表（默认申万二级，过滤公司数过少的历史重复项）。"""
    if SECTOR_STD == "申万一级":
        return SW_L1
    sql = (
        "SELECT sector FROM (SELECT sector, count(DISTINCT companycode) n "
        "FROM basic_sector WHERE sector_std='申万二级' GROUP BY sector) t "
        f"WHERE n >= {min_companies} ORDER BY sector"
    )
    return [x.strip() for x in ssh_query(sql).strip().split("\n") if x.strip()]


def ssh_query(sql: str, timeout: int = 180) -> str:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", SSH_PORT, SSH_HOST,
           f"docker exec -i kg-value-pg psql -U {PG_USER} -d {PG_DB} -t -A -F $'\\t'"]
    p = subprocess.run(cmd, input=sql, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[:300])
    return p.stdout


def fetch(sectors: list[str], years: list[int]) -> dict[str, dict[str, dict[str, float]]]:
    latest = ssh_query("SELECT max(reportdate) FROM fin_account WHERE type_='raw' AND parent='0'").strip().split("\t")[0]
    prev_q = f"{int(latest[:4])-1}{latest[4:]}"
    dates = sorted({f"{y}-12-31" for y in years} | {latest, prev_q})
    sl = ", ".join(f"'{s}'" for s in sectors)
    al = ", ".join(f"'{a}'" for a in ACCOUNTS)
    dl = ", ".join(f"'{d}'" for d in dates)
    sql = (
        "SELECT s.sector, f.reportdate, f.account, sum(f.value) "
        "FROM fin_account f JOIN basic_sector s ON f.companycode=s.companycode "
        f"WHERE s.sector_std='{SECTOR_STD}' AND s.sector IN ({sl}) "
        "AND f.type_='raw' AND f.parent='0' "
        f"AND f.reportdate IN ({dl}) AND f.account IN ({al}) "
        "GROUP BY s.sector, f.reportdate, f.account"
    )
    out: dict[str, dict[str, dict[str, float]]] = {s: {} for s in sectors}
    for line in ssh_query(sql).strip().split("\n"):
        p = [c.strip() for c in line.split("\t")]
        if len(p) < 4:
            continue
        sec, rdate, acct, v = p[0], p[1], p[2], p[3]
        if sec not in out:
            continue
        try:
            out[sec].setdefault(rdate, {})[acct] = float(v)
        except ValueError:
            continue
    return out


def _yoy(c, p):
    return (c / p - 1) if (c is not None and p is not None and p != 0) else None


def to_records(d, annual=True):
    dates = [x for x in sorted(d) if (not annual) or x.endswith("-12-31")]
    return [{"reportdate": x, "data": {"asset": [{"account": a, "value": v} for a, v in d[x].items()]}}
            for x in dates]


def build_fields(d):
    rev = d.get("营业总收入") or d.get("营业收入")
    np_ = d.get("净利润")
    return {
        "revenue": rev, "net_profit": np_,
        "cfo": d.get("经营活动产生的现金流量净额"), "assets": d.get("资产总计"),
        "ar": d.get("应收账款"), "notes": d.get("应收票据"), "rf": d.get("应收款项融资"),
        "ca": d.get("合同资产"), "other_recv": d.get("其他应收款"),
        "ap": d.get("应付账款"), "cogs": d.get("营业成本"),
        "fin_in": d.get("筹资活动产生的现金流量净额"),
        "inv_out": d.get("投资活动产生的现金流量净额"),
        "cl": d.get("合同负债"),
        "margin": (np_ / rev) if (rev and np_ is not None) else None,
    }


def _pct(v, nd=0):
    return f"{v*100:+.{nd}f}%" if v is not None else "—"


def _yi(v):
    return f"{v/1e8:+,.0f}"


def _get_delta(rows, acct):
    for r in rows:
        if r["account"] == acct:
            return r["delta"]
    return None


# ── 阶段解读（把 detect_phases 的机械标签翻译成业务叙事）────────────────

def _phase_narrative(phases, margin, capex_int, lev, debt, rev_growth):
    """给每个阶段补「关键证据 + 业务解读」。"""
    out = []
    for i, p in enumerate(phases, 1):
        ys = p["years"]
        y0, y1 = ys[0], ys[-1]
        ev = []
        # 净利率变化
        m0, m1 = margin.get(y0), margin.get(y1)
        if m0 is not None and m1 is not None:
            ev.append(f"净利率 {m0*100:.1f}%→{m1*100:.1f}%")
        # capex 强度
        c0, c1 = capex_int.get(y0), capex_int.get(y1)
        if c0 is not None and c1 is not None:
            ev.append(f"capex强度 {c0*100:.0f}%→{c1*100:.0f}%")
        # 负债率
        l0, l1 = lev.get(y0), lev.get(y1)
        if l0 is not None and l1 is not None:
            ev.append(f"负债率 {l0*100:.0f}%→{l1*100:.0f}%")
        # 有息负债
        dd0, dd1 = debt.get(y0), debt.get(y1)
        if dd0 is not None and dd1 is not None:
            ev.append(f"有息负债 {dd0/1e8:.0f}→{dd1/1e8:.0f}亿")
        # 阶段内营收增速方向
        gs = [rev_growth.get(y) for y in ys if y in rev_growth]
        g_txt = ""
        if gs:
            avg = sum(gs) / len(gs)
            g_txt = "扩张" if avg > 0.03 else ("收缩" if avg < -0.03 else "平稳")
        # 业务解读
        label = p["label"]
        interp = _interpret(label, g_txt, m0, m1)
        out.append({"n": i, "start": p["start"], "end": p["end"], "label": label,
                    "evidence": "、".join(ev), "g": g_txt, "interp": interp})
    return out


def _interpret(label, g, m0, m1):
    """机械标签 → 业务含义（有边界表达）。"""
    lever = label.split("+")[0]
    asset = label.split("+")[1] if "+" in label else ""
    parts = []
    if "去杠杆" in lever:
        parts.append("还债降负债")
    elif "加杠杆" in lever:
        parts.append("加杠杆")
    if "硬化" in asset:
        parts.append("资金在往厂房设备沉淀")
    elif "软化" in asset:
        parts.append("硬资产占比下降")
    if m0 is not None and m1 is not None:
        if m1 - m0 > 0.01:
            parts.append("盈利在改善")
        elif m1 - m0 < -0.01:
            parts.append("盈利在恶化")
    if not parts:
        return "结构平稳，无显著动作"
    return "，".join(parts) + "（自动解读，需结合行业事件确认）"


def cashflow_picture(cfo, cfi, cff):
    """三大活动现金流画像（cash-flow.md 的 8 种组合）。"""
    def s(v):
        return None if v is None else ("+" if v > 0 else "-")
    key = (s(cfo), s(cfi), s(cff))
    m = {
        ("+", "-", "+"): "经营+融资双输血扩张——重点看扩张收益前景与偿债保障",
        ("+", "-", "-"): "最强组合——经营现金流同时支撑投资、还债、分红且有余力",
        ("+", "+", "-"): "经营稳健+投资收获期，还债或回报股东——健康",
        ("+", "+", "+"): "三处进钱不投资——查资金沉淀目的（并购前兆或利益侵占）",
        ("-", "+", "+"): "主营造血衰竭，靠变卖资产+借钱续命——卖资产不可持续",
        ("-", "-", "+"): "经营惨淡但融资渠道尚通，借钱过日子——判断能否翻盘",
        ("-", "+", "-"): "主营恶化+债主逼债，资金链极易断裂",
        ("-", "-", "-"): "三大活动全部净流出：最差情形，财务地雷",
    }
    return m.get(key, "数据不足")


def _cycle_phases(rev_growth, ys):
    """把逐年营收增速阶段合并成结构化周期阶段 [(stage, start, end)]。"""
    segs = []
    for i, y in enumerate(ys[1:], 1):
        g = rev_growth.get(y)
        if g is None:
            continue
        gp = rev_growth.get(ys[i-1])
        st = "扩张" if g > 0 else "下行"
        if gp is not None:
            if g > 0 and gp <= 0:
                st = "反转向上"
            elif g < 0 and gp > 0:
                st = "见顶"
        if segs and segs[-1][0] == st:
            segs[-1][2] = y
        else:
            segs.append([st, y, y])
    return segs


def _phase_intent(stage, cfo, debt, inv, fa, capex_int_start, capex_int_end, m_s, m_e):
    """从阶段资金流读出「意图」：周期阶段为主，现金流特征为辅。"""
    cash = "赚钱" if cfo > 0 else "失血"
    debt_txt = "还债" if debt < 0 else ("借钱" if debt > 0 else "债务平稳")
    inv_txt = "补库存" if inv > 0 else ("去库存" if inv < 0 else "库存平稳")
    capex_txt = ""
    if capex_int_start is not None and capex_int_end is not None:
        if capex_int_end - capex_int_start > 0.02:
            capex_txt = "、加大扩产"
        elif capex_int_start - capex_int_end > 0.02:
            capex_txt = "、收紧缩产"
    m_txt = ""
    if m_s is not None and m_e is not None:
        m_txt = "、盈利改善" if m_e - m_s > 0.01 else ("、盈利恶化" if m_s - m_e > 0.01 else "")
    # 命名：以周期阶段（营收/盈利方向）为主
    if stage == "扩张":
        if m_s is not None and m_s < 0.01:
            name = "低谷修复期"
        elif debt < 0:
            name = "景气兑现期"
        else:
            name = "扩张期"
    elif stage == "见顶":
        name = "见顶回落期"
    elif stage == "下行":
        if m_e is not None and m_e < 0:
            name = "亏损磨底期"
        else:
            name = "底部出清期"
    elif stage == "反转向上":
        name = "反转期"
    else:
        name = "调整期"
    story = f"{cash}、{debt_txt}、{inv_txt}{capex_txt}{m_txt}"
    return name, story


def phase_journey(d: dict, rev_growth: dict, ys: list, yi: float = 1e8) -> list:
    """分阶段德尔塔：每个阶段的钱流动 + 读出的意图（发展历程主体）。

    分段 = 营收增速方向 + 现金流方向双重拐点（赚钱→失血切换点也是阶段边界）。
    """
    base = _cycle_phases(rev_growth, ys)
    np_year = {y: (d.get(f"{y}-12-31", {}).get("净利润") or 0) for y in ys}
    # 在营收阶段内，按净利润转正点（亏损→回正）再切一刀
    seg = []
    for stage, s, e in base:
        yrs = [str(y) for y in ys if int(s) <= int(y) <= int(e)]
        split_at = None
        for i, y in enumerate(yrs):
            if i > 0 and np_year[y] > 0 and np_year[yrs[i-1]] <= 0:
                split_at = y
                break
        if split_at and split_at != yrs[0]:
            seg.append([stage, yrs[0], str(int(split_at) - 1)])
            seg.append([stage, split_at, yrs[-1]])
        else:
            seg.append([stage, s, e])
    phases = seg
    rows = []
    for i, (stage, sy, ey) in enumerate(phases, 1):
        prev = int(sy) - 1
        s_date, e_date = f"{prev}-12-31", f"{ey}-12-31"
        if s_date not in d or e_date not in d:
            continue
        ds, de = d[s_date], d[e_date]
        def gd(a):
            return (de.get(a) or 0) - (ds.get(a) or 0)
        # 现金流是「流量」，用阶段内各年之和；资产负债表是「存量」，用 Δ
        cfo = sum(d.get(f"{y}-12-31", {}).get("经营活动产生的现金流量净额") or 0
                  for y in range(int(sy), int(ey) + 1))
        st_d = gd("短期借款")
        lt_d = gd("长期借款")
        debt = st_d + lt_d
        inv = gd("存货")
        fa = gd("固定资产") + gd("在建工程")
        cash = gd("货币资金")
        ar = gd("应收账款")
        rev_s = ds.get("营业总收入") or ds.get("营业收入")
        rev_e = de.get("营业总收入") or de.get("营业收入")
        np_s = ds.get("净利润")
        np_e = de.get("净利润")
        m_s = np_s / rev_s if (rev_s and np_s is not None) else None
        m_e = np_e / rev_e if (rev_e and np_e is not None) else None
        capex_s = ds.get("购建固定资产、无形资产和其他长期资产支付的现金")
        capex_e = de.get("购建固定资产、无形资产和其他长期资产支付的现金")
        ci_s = capex_s / rev_s if (rev_s and capex_s is not None) else None
        ci_e = capex_e / rev_e if (rev_e and capex_e is not None) else None
        name, story = _phase_intent(stage, cfo, debt, inv, fa, ci_s, ci_e, m_s, m_e)
        rows.append({
            "n": i, "stage": stage, "start": sy, "end": ey, "name": name,
            "cfo": cfo, "debt": debt, "st_debt": st_d, "lt_debt": lt_d,
            "inv": inv, "fa": fa, "cash": cash, "ar": ar,
            "m_start": m_s, "m_end": m_e, "ci_start": ci_s, "ci_end": ci_e,
            "story": story,
        })
    return rows


def report(sector: str, years: list[int], data: dict | None = None) -> str:
    if data is None:
        data = fetch(get_sectors(), years)
    d = data[sector]
    records = to_records(d)
    annual = sorted(x for x in d if x.endswith("-12-31"))
    latest = max(d)
    yi = 1e8
    start, end = f"{years[0]}-12-31", f"{years[-1]}-12-31"

    # ── 逐年指标序列 ──
    rev = {}
    np_ = {}
    margin = {}
    capex_int = {}
    lev = {}
    hard = {}
    debt = {}
    for dt in annual:
        v = d[dt]
        y = dt[:4]
        r = v.get("营业总收入") or v.get("营业收入")
        n = v.get("净利润")
        if r:
            rev[y] = r
            if n is not None:
                np_[y] = n
                margin[y] = n / r
        c = v.get("购建固定资产、无形资产和其他长期资产支付的现金")
        if r and c is not None:
            capex_int[y] = c / r
        if v.get("资产总计"):
            lev[y] = v.get("负债合计", 0) / v["资产总计"]
            hard[y] = (v.get("固定资产", 0) + v.get("在建工程", 0)) / v["资产总计"]
        debt[y] = (v.get("短期借款", 0) + v.get("长期借款", 0))
    ys = sorted(rev)
    rev_growth = {}
    for i in range(1, len(ys)):
        rev_growth[ys[i]] = _yoy(rev[ys[i]], rev[ys[i-1]])

    # ── 1. 增量核算 ──
    delta = delta_engine.analyze_sources_uses(records, start, end)
    uses, liab, eq = delta["asset_uses"], delta["liab_sources"], delta["equity_sources"]
    top_u = [u for u in uses if u["account"] != "资产总计"][:5]
    top_s = sorted([u for u in liab + eq if u["account"] not in ("负债合计", "所有者权益合计")],
                   key=lambda x: -abs(x["delta"]))[:5]
    d_fa = (_get_delta(uses, "固定资产") or 0) + (_get_delta(uses, "在建工程") or 0)
    d_retained = _get_delta(eq, "未分配利润") or 0
    d_borrow = (_get_delta(liab, "短期借款") or 0) + (_get_delta(liab, "长期借款") or 0) + (_get_delta(liab, "应付债券") or 0)
    d_ap = (_get_delta(liab, "应付账款") or 0) + (_get_delta(liab, "应付票据") or 0)
    d_cash = _get_delta(uses, "货币资金") or 0
    d_inv = _get_delta(uses, "存货") or 0
    d_ar = _get_delta(uses, "应收账款") or 0
    total_src = delta["total_sources"] or 1

    # ── 2. 逐年核查 ──
    deltas = compute_yoy_delta(records)
    anomalies = scan_self(deltas)
    traj = {}
    for y, acct, dv in deltas:
        if acct in ("营业总收入", "营业收入", "净利润", "经营活动产生的现金流量净额",
                    "存货", "应收账款", "固定资产", "在建工程", "短期借款", "长期借款"):
            traj.setdefault(acct, {})[y] = dv / yi
    traj_years = sorted({y for y, _, _ in deltas})

    # ── 3. 分阶段 ──
    series = {dt[:4]: {"lev": lev.get(dt[:4], 0), "hard": hard.get(dt[:4], 0), "interest": debt.get(dt[:4], 0)}
              for dt in annual}
    phases = detect_phases(series)
    phase_rows = _phase_narrative(phases, margin, capex_int, lev, debt, rev_growth)

    # ── 4. 10 信号 ──
    latest_annual = f"{years[-1]}-12-31"
    fields_by = {s: build_fields(data[s][latest_annual]) for s in data if latest_annual in data[s]}
    margins = sorted(f["margin"] for f in fields_by.values() if f.get("margin") is not None)
    med = margins[len(margins)//2] if margins else None
    iqr = (margins[(3*len(margins))//4] - margins[len(margins)//4]) if len(margins) >= 4 else None
    for s in fields_by:
        fields_by[s]["sector_median"] = med
        fields_by[s]["sector_iqr"] = iqr if (iqr and iqr > 0) else None
    cohorts = {}
    for rid, expose in _RULE_EXPOSES.items():
        vals = []
        for f in fields_by.values():
            try:
                v = expose(f)
                if v is not None:
                    vals.append(v)
            except (ZeroDivisionError, TypeError, KeyError):
                pass
        cohorts[_COHORT_ID.get(rid, rid)] = vals
    engine = build_engine({str(years[-1]): cohorts})
    sig = summarize(engine(fields_by[sector], str(years[-1])))

    # ── 周期边界 ──
    boundaries = []
    prev_g = None
    for i in range(1, len(ys)):
        g = rev_growth.get(ys[i])
        if g is not None and prev_g is not None and prev_g != 0 and ((g > 0 and prev_g < 0) or (g < 0 and prev_g > 0)):
            boundaries.append(ys[i])
        prev_g = g if g is not None else prev_g
    prev_m = None
    for y in ys:
        m = margin.get(y)
        if m is not None and prev_m is not None and abs(m - prev_m) >= 0.03 and y not in boundaries:
            boundaries.append(y)
        prev_m = m
    boundaries = sorted(set(boundaries))

    # ── 最新季度 ──
    prev_q = f"{int(latest[:4])-1}{latest[4:]}"
    cur, curp = d.get(latest, {}), d.get(prev_q, {})
    q_rev = cur.get("营业总收入") or cur.get("营业收入")
    q_rev_p = curp.get("营业总收入") or curp.get("营业收入")
    q_rev_yoy = _yoy(q_rev, q_rev_p)

    # 发展历程（分阶段德尔塔 = 报告核心）
    journey = phase_journey(d, rev_growth, ys)

    # ── 最新年报的完整分析数据（逐科目/利润表/现金流/勾稽）──
    d0 = d[annual[-1]]
    dp0 = d[annual[-2]]
    rev0 = d0.get("营业总收入") or d0.get("营业收入")
    revp0 = dp0.get("营业总收入") or dp0.get("营业收入")
    np0 = d0.get("净利润")
    cfo0 = d0.get("经营活动产生的现金流量净额")
    cfi0 = d0.get("投资活动产生的现金流量净额")
    cff0 = d0.get("筹资活动产生的现金流量净额")
    capex0 = d0.get("购建固定资产、无形资产和其他长期资产支付的现金")
    cfs0 = d0.get("销售商品、提供劳务收到的现金")
    cfp0 = d0.get("购买商品、接受劳务支付的现金")
    cfb0 = d0.get("取得借款收到的现金")
    cfd0 = d0.get("偿还债务支付的现金")
    cogs0 = d0.get("营业成本")
    ta0 = d0.get("资产总计")
    eq0 = d0.get("所有者权益合计")
    ar0 = d0.get("应收账款"); arp0 = dp0.get("应收账款")
    inv0 = d0.get("存货"); invp0 = dp0.get("存货")
    fa0 = d0.get("固定资产"); fap0 = dp0.get("固定资产")
    cip0 = d0.get("在建工程")
    gd0 = d0.get("商誉")
    cash0 = d0.get("货币资金")
    cl0 = d0.get("合同负债"); clp0 = dp0.get("合同负债")
    st0 = d0.get("短期借款"); lt0 = d0.get("长期借款"); bd0 = d0.get("应付债券")
    rev_yoy0 = _yoy(rev0, revp0)
    ar_yoy = _yoy(ar0, arp0)
    inv_yoy = _yoy(inv0, invp0)
    cl_yoy = _yoy(cl0, clp0)
    debt0 = (st0 or 0) + (lt0 or 0) + (bd0 or 0)
    gross_m = (rev0 - cogs0) / rev0 if (rev0 and cogs0 is not None) else None
    sell_r = d0.get("销售费用") / rev0 if (rev0 and d0.get("销售费用") is not None) else None
    admin_r = d0.get("管理费用") / rev0 if (rev0 and d0.get("管理费用") is not None) else None
    fin_r = d0.get("财务费用") / rev0 if (rev0 and d0.get("财务费用") is not None) else None
    rd_r = d0.get("研发费用") / rev0 if (rev0 and d0.get("研发费用") is not None) else None
    cash_ratio = cfs0 / rev0 if (cfs0 and rev0) else None
    earn_cash = cfo0 / np0 if (cfo0 is not None and np0) else None
    fcf = cfo0 - capex0 if (cfo0 is not None and capex0 is not None) else None

    # ══════════ 组装报告（叙事层）══════════
    L = []
    L.append(f"# {sector}行业 · 财务深度分析（{years[0]}–{years[-1]}）")
    L.append("")
    L.append(f"> 数据来源：长沙服务器 profeto_cleaned.fin_account（{SECTOR_STD}行业聚合，最新 {latest}）。"
             f"本报告为财务分析方法论演示，不构成投资建议。")
    L.append("")

    # 一句话判断 + 核心矛盾
    stage_seq = _evo(rev_growth, ys)
    L.append(f"**一句话判断**：{sector}行业十年走完「{stage_seq}」的周期，"
             f"当前处于{_last_stage(rev_growth, ys)}；最新季度（{latest[:7]}）营收同比 {_pct(q_rev_yoy, 1)}。")
    L.append("")
    last_np = np_.get(ys[-1])
    last_margin = margin.get(ys[-1])
    L.append(f"**核心矛盾**：{_core_contradiction(rev_growth, ys, d_fa, last_margin, d_borrow)}")
    L.append("")

    # 一、发展历程（德尔塔法：分阶段钱流动 = 报告核心）
    L.append("## 一、发展历程（德尔塔法：每个阶段钱怎么流 = 当时在干什么）")
    L.append("")
    for j in journey:
        L.append(f"### 阶段{j['n']} · {j['name']}（{j['start']}–{j['end']}）")
        L.append("")
        L.append("```")
        L.append(f"经营现金流 {_yi(j['cfo'])} 亿（{'赚到真金白银' if j['cfo'] > 0 else '失血'}）")
        if j['st_debt']:
            L.append(f"短期借款 {_yi(j['st_debt'])} 亿")
        if j['lt_debt']:
            L.append(f"长期借款 {_yi(j['lt_debt'])} 亿")
        if j['inv']:
            L.append(f"存货 {_yi(j['inv'])} 亿（{'补库存' if j['inv'] > 0 else '去库存'}）")
        L.append(f"固定资产+在建 {_yi(j['fa'])} 亿")
        L.append("```")
        L.append("")
        ci_txt = ""
        if j['ci_start'] is not None and j['ci_end'] is not None:
            ci_txt = f"（capex 强度 {j['ci_start']*100:.0f}%→{j['ci_end']*100:.0f}%）"
        L.append(f"**读意图**：{j['story']}。{ci_txt}")
        L.append("")
    L.append("**历程总结**：" + " → ".join(f"{j['name']}" for j in journey) + "。")
    L.append("")

    # 二、快速诊断（现金流画像）
    L.append("")
    L.append(f"- {ys[-1]} 年三大活动现金流：经营 {_yi(cfo0)} / 投资 {_yi(cfi0)} / 筹资 {_yi(cff0)} → **{cashflow_picture(cfo0, cfi0, cff0)}**")
    L.append("")

    # 三、增量核算（十年总账，验账用）
    L.append("## 三、增量核算（十年总账，验账用）")
    L.append("")
    L.append("| Δ资产 | Δ负债 | Δ权益 | 资产端 Top3（钱花到哪） | 负债+权益端 Top3（钱从哪来） |")
    L.append("|---|---|---|---|---|")
    u3 = "、".join(f"{u['account']} {_yi(u['delta'])}" for u in top_u[:3])
    s3 = "、".join(f"{s['account']} {_yi(s['delta'])}" for s in top_s[:3])
    L.append(f"| {_yi(delta['total_uses'])} 亿 | {_yi(delta['total_liab'])} 亿 | {_yi(delta['total_equity'])} 亿 | {u3} | {s3} |")
    L.append("")
    L.append(f"**恒等式闭合**：Δ资产 {_yi(delta['total_uses'])} = Δ负债 {_yi(delta['total_liab'])} + Δ权益 {_yi(delta['total_equity'])}"
             f"（偏差 {delta['identity_diff']/yi:.1f} 亿 {'✓' if delta['identity_ok'] else '⚠️'}）。")
    L.append("")
    L.append("**核算结论**：")
    L.append(f"- 十年扩张的钱，{_source_structure(d_retained, d_borrow, d_ap, total_src)}；")
    L.append(f"- 权益端{'由留存主导（未分配利润 ' + _yi(d_retained) + ' 亿），股权融资依赖低' if d_retained > 0 else '以资本公积/少数股东为主'}；")
    L.append(f"- 资产端{_use_structure(d_fa, d_inv, d_ar, d_cash)}。")
    L.append("")

    # 四、逐年核查
    L.append("## 四、逐年增量核查（哪一年突变）")
    L.append("")
    if anomalies:
        L.append("| 年份 | 科目 | Δ（亿元） | 偏离度(z) |")
        L.append("|---|---|---:|---:|")
        for a in anomalies[:8]:
            arrow = "↑↑" if a["delta_yi"] > 0 else "↓↓"
            L.append(f"| {a['year']} | {a['account']} {arrow} | {a['delta_yi']:+.1f} | {a['z']:.1f} |")
    else:
        L.append("（未发现 |z|≥2.5 的显著自比异常——变化是渐进式的，没有单年暴雷/暴涨。）")
    L.append("")
    L.append("**关键科目逐年 Δ（亿元）**：")
    L.append("| 科目 | " + " | ".join(traj_years) + " |")
    L.append("|" + "---|" * (len(traj_years)+1))
    for acct in traj:
        L.append(f"| {acct} | " + " | ".join(f"{traj[acct].get(y, 0):+.0f}" if traj[acct].get(y) is not None else "" for y in traj_years) + " |")
    L.append("")
    L.append(f"**读法**：{_reading(rev_growth, np_, traj, ys)}")
    L.append("")

    # 五、资产负债表逐科目
    L.append(f"## 五、资产负债表逐科目（{ys[-1]} 年报）")
    L.append("")
    L.append("| 科目 | 金额(亿) | 占总资产% | 同比 | 要点 |")
    L.append("|---|---:|---:|---:|---|")
    def _v(v):
        return "—" if v is None else f"{v/yi:,.0f}"
    def _share(v, base):
        return "—" if (v is None or not base) else f"{v/base*100:.0f}%"
    ar_note = ("⚠️增速快于营收" if (ar_yoy is not None and rev_yoy0 is not None and ar_yoy > rev_yoy0) else "与营收同步")
    inv_note = ("⚠️被动累库" if (inv_yoy is not None and rev_yoy0 is not None and inv_yoy > rev_yoy0 + 0.1) else ("去库" if (inv_yoy is not None and inv_yoy < 0) else "正常"))
    gd_note = (f"⚠️占净资产 {gd0/eq0*100:.0f}%" if (gd0 and eq0 and gd0/eq0 > 0.3) else (f"占净资产 {gd0/eq0*100:.0f}%" if (gd0 and eq0) else "无"))
    L.append(f"| 货币资金 | {_v(cash0)} | {_share(cash0, ta0)} | — | 准现金，覆盖短债 |")
    L.append(f"| 应收账款 | {_v(ar0)} | {_share(ar0, ta0)} | {_pct(ar_yoy,1)} | {ar_note} |")
    L.append(f"| 存货 | {_v(inv0)} | {_share(inv0, ta0)} | {_pct(inv_yoy,1)} | {inv_note} |")
    L.append(f"| 固定资产 | {_v(fa0)} | {_share(fa0, ta0)} | {_pct(_yoy(fa0, fap0),1)} | 产能投入 |")
    L.append(f"| 在建工程 | {_v(cip0)} | {_share(cip0, ta0)} | — | 转固后的折旧冲击 |")
    L.append(f"| 商誉 | {_v(gd0)} | — | — | {gd_note} |")
    L.append(f"| 合同负债 | {_v(cl0)} | — | {_pct(cl_yoy,1)} | 订单先行信号 |")
    L.append("")
    if debt0 is not None and cash0 is not None and eq0:
        L.append(f"**净有息负债率** =（有息负债 {debt0/yi:,.0f} 亿 − 货币资金 {cash0/yi:,.0f} 亿）/ 净资产 = {(debt0-cash0)/eq0*100:.0f}%（制造业 >50% 重点关注）")
        L.append("")

    # 六、利润表逐科目
    L.append(f"## 六、利润表逐科目（{ys[-1]} 年报）")
    L.append("")
    L.append(f"- 毛利率 {_pct(gross_m,1)} → 净利率 {_pct(last_margin,1)}（差值反映费用与减值负担）")
    L.append(f"- 三费率：销售 {_pct(sell_r,1)} / 管理 {_pct(admin_r,1)} / 财务 {_pct(fin_r,1)}；研发 {_pct(rd_r,1)}")
    L.append("")

    # 七、现金流量表
    L.append(f"## 七、现金流量表分析（{ys[-1]} 年报）")
    L.append("")
    L.append(f"- 收现比 = 销售收现/营收 = {cash_ratio:.2f}（实测中位约 1.0；<1 关注）" if cash_ratio is not None else "- 收现比：数据不足（金融等行业无销售收现口径）")
    L.append(f"- 盈余现金保障倍数 = 经营现金流/净利润 = {earn_cash:.2f}（>1 合格）" if earn_cash is not None else "- 盈余现金保障倍数：数据不足")
    L.append(f"- 三大活动画像：**{cashflow_picture(cfo0, cfi0, cff0)}**")
    L.append(f"- FCF = 经营现金流 − capex = {_yi(fcf)} 亿（{'造血能力强' if fcf is not None and fcf > 0 else '需外部融资补缺口'}）")
    L.append("")

    # 八、勾稽验证
    L.append("## 八、勾稽验证")
    L.append("")
    if cfs0 and rev0:
        theo = rev0 * 1.13
        dpc = (cfs0 - theo) / theo * 100
        L.append(f"- 销售收现勾稽：实际 {cfs0/yi:,.0f} 亿 vs 理论(营收×1.13) {theo/yi:,.0f} 亿，偏差 {dpc:+.0f}%（{'基本吻合' if abs(dpc) < 10 else '⚠️偏离，查票据/预收/口径'}）")
    if cfp0 and cogs0 and inv0 is not None and invp0 is not None:
        theo_p = (cogs0 + (inv0 - invp0)) * 1.13
        if theo_p:
            dpc2 = (cfp0 - theo_p) / theo_p * 100
            L.append(f"- 购货付现勾稽：实际 {cfp0/yi:,.0f} 亿 vs 理论(成本+存货增)×1.13 {theo_p/yi:,.0f} 亿，偏差 {dpc2:+.0f}%")
    if cfb0 is not None and cfd0 is not None:
        L.append(f"- 有息负债勾稽：取得借款 {cfb0/yi:,.0f} 亿 − 偿还 {cfd0/yi:,.0f} 亿 = 净融资 {((cfb0-cfd0)/yi):+,.0f} 亿")
    L.append("")

    # 九、舞弊排查
    L.append("## 九、舞弊排查（红旗清单）")
    L.append("")
    flags = []
    if ar_yoy is not None and rev_yoy0 is not None and ar_yoy > rev_yoy0:
        flags.append(f"应收增速 {_pct(ar_yoy,1)} 快于营收 {_pct(rev_yoy0,1)}")
    if cash_ratio is not None and cash_ratio < 1:
        flags.append(f"收现比 {cash_ratio:.2f} < 1")
    if earn_cash is not None and earn_cash < 1:
        flags.append(f"盈余现金保障 {earn_cash:.2f} < 1")
    if gd0 and eq0 and gd0/eq0 > 0.3:
        flags.append(f"商誉/净资产 {gd0/eq0*100:.0f}% > 30%")
    if flags:
        for f in flags:
            L.append(f"- ⚠️ {f}")
    else:
        L.append("- 未命中红旗——无应收/现金流/商誉异常特征。")
    L.append("")

    # 十、周期分层与情景
    L.append("## 十、周期分层与情景推演")
    L.append("")
    L.append(f"- **周期边界**（营收增速拐点/净利率中枢跳变）：{boundaries if boundaries else '无显著边界'}")
    L.append(f"- **当前定位**：{_last_stage(rev_growth, ys)}（营收增速 {_pct(rev_growth.get(ys[-1]), 1)}；净利率 {margin.get(ys[-1], 0)*100:.1f}%，近三年 {_margin_trend(margin, ys)}）")
    L.append(f"- **情景 A（需求企稳）**：营收增速回正，净利率从底部 {margin.get(ys[-1], 0)*100:.1f}% 修复 → 反转向上")
    L.append(f"- **情景 B（磨底）**：需求弱、产能未出清，净利率在 {margin.get(ys[-1], 0)*100:.1f}% 附近低位震荡")
    L.append("- **情景 C（出清）**：产能出清+并购重组，供给收缩 → 下一轮景气启动")
    L.append(f"- **触发信号**：营收增速回正、capex 强度见顶回落、经营现金流转正")
    L.append("")

    # 十一、10 信号
    L.append("## 十一、财务规律信号（10 条留出验证）")
    L.append("")
    fired = [k for k, v in sig["lights"].items() if v in ("🔴", "🟢")]
    if fired:
        for k, v in sig["lights"].items():
            L.append(f"- {v} {k}")
    else:
        L.append("10 条信号均未触发——**该行业无应收极端/利润现金流错位/融资扩张等异常特征**（相对全行业分位不高），本身是有意义的结论。")
    L.append("")

    # 十二、结论与值得关注
    L.append("## 十二、结论与值得关注")
    L.append("")
    notes = []
    if last_margin is not None and last_margin < 0.03:
        notes.append(f"1. 净利率仅 {last_margin*100:.1f}%（历史低分位）——盈利质量是否见底，是反转的第一观察点。")
    if d_fa > 0 and (rev_growth.get(ys[-1], 0) < 0):
        notes.append(f"2. 下行期仍在扩产（Δ固定资产+在建 {_yi(d_fa)} 亿）——逆周期扩产的资金来源与投产后的折旧冲击。")
    if last_np is not None and rev_growth.get(ys[-1], 0) < 0 and last_np > np_.get(ys[-2], 0):
        notes.append(f"3. {ys[-1]} 年净利润回升（{_yi(last_np - np_.get(ys[-2], 0))} 亿）但营收仍负——利润先行修复的持续性，需跟踪成本端。")
    for n in notes:
        L.append(n)
    L.append("")
    L.append("---")
    L.append("**数据来源**：长沙服务器 profeto_cleaned.fin_account（" + SECTOR_STD + "行业聚合）。本报告为财务分析方法论演示，不构成投资建议。")
    return "\n".join(L)


# ── 叙事辅助 ──────────────────────────────────────────────────────────────

def _evo(rev_growth, ys):
    segs = []
    for i, y in enumerate(ys[1:], 1):
        g = rev_growth.get(y)
        if g is None:
            continue
        gp = rev_growth.get(ys[i-1])
        st = "扩张" if g > 0 else "下行"
        if gp is not None:
            if g > 0 and gp <= 0:
                st = "反转向上"
            elif g < 0 and gp > 0:
                st = "见顶"
        if segs and segs[-1][0] == st:
            segs[-1][2] = y
        else:
            segs.append([st, y, y])
    return " → ".join(f"{s}({a}-{b})" if a != b else f"{s}({a})" for s, a, b in segs)


def _last_stage(rev_growth, ys):
    g = rev_growth.get(ys[-1])
    gp = rev_growth.get(ys[-2])
    if g is None:
        return "数据不足"
    if g > 0 and (gp is None or gp <= 0):
        return "反转向上"
    if g < 0 and (gp is None or gp > 0):
        return "见顶回落"
    if g > 0:
        return "扩张"
    return "下行"


def _core_contradiction(rev_growth, ys, d_fa, last_margin, d_borrow):
    g = rev_growth.get(ys[-1], 0)
    if g < 0 and d_fa > 0:
        return f"行业盈利下行（净利率仅 {last_margin*100:.1f}%）但仍在逆周期扩产（Δ固定资产+在建 {_yi(d_fa)} 亿）——产能未出清，是'磨底'还是'继续下探'取决于需求。"
    if g < 0:
        return f"行业处于下行期（营收增速 {_pct(g, 1)}），净利率 {last_margin*100:.1f}% 处于低位。"
    return f"行业处于扩张期（营收增速 {_pct(g, 1)}），扩产 {_yi(d_fa)} 亿，景气与资本开支同步。"


def _source_structure(d_retained, d_borrow, d_ap, total_src):
    parts = []
    if d_retained > 0:
        parts.append(f"留存收益 {_yi(d_retained)} 亿（占 {d_retained/total_src*100:.0f}%）")
    if d_borrow > 0:
        parts.append(f"新增借款 {_yi(d_borrow)} 亿（占 {d_borrow/total_src*100:.0f}%）")
    if d_ap > 0:
        parts.append(f"占上游资金 {_yi(d_ap)} 亿（占 {d_ap/total_src*100:.0f}%）")
    if not parts:
        return "以权益端为主"
    return "主要来自" + " + ".join(parts)


def _use_structure(d_fa, d_inv, d_ar, d_cash):
    parts = []
    if d_fa > 0:
        parts.append(f"扩产（固定资产+在建 {_yi(d_fa)} 亿）")
    if d_inv > 0:
        parts.append(f"备货（存货 {_yi(d_inv)} 亿）")
    if d_ar > 0:
        parts.append(f"垫款（应收 {_yi(d_ar)} 亿）")
    if d_cash > 0:
        parts.append(f"囤现金 {_yi(d_cash)} 亿")
    return " + ".join(parts) if parts else "无明显大额资产变动"


def _reading(rev_growth, np_, traj, ys):
    # 找营收增速的峰值/谷值年
    if not ys:
        return "—"
    peak = max(ys, key=lambda y: rev_growth.get(y, -1))
    trough = min(ys, key=lambda y: rev_growth.get(y, 1))
    last = ys[-1]
    # 最近一年营收 vs 净利润的方向背离
    rev_last = traj.get("营业总收入", {}).get(last) or traj.get("营业收入", {}).get(last)
    np_last = traj.get("净利润", {}).get(last)
    parts = []
    if rev_growth.get(peak, 0) > 0:
        parts.append(f"{peak} 年是营收增速顶点（{_pct(rev_growth.get(peak), 1)}）")
    if rev_growth.get(trough, 0) < 0:
        parts.append(f"{trough} 年是营收增速谷底（{_pct(rev_growth.get(trough), 1)}）")
    if rev_last is not None and rev_last < 0 and np_last is not None and np_last > 0:
        parts.append(f"{last} 年出现分化——营收仍 {rev_last:+.0f} 亿，但净利润 {np_last:+.0f} 亿回正，典型'营收未起、利润先起'（成本端修复）")
    if not parts:
        parts.append("营收与利润基本同步，无显著背离")
    return "；".join(parts)


def _margin_trend(margin, ys):
    m = [margin.get(y) for y in ys[-3:] if y in margin]
    if len(m) < 2:
        return "—"
    return "回升" if m[-1] > m[0] else "下移"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sector", nargs="?", help="申万一级行业名")
    ap.add_argument("--years", default="2015-2025")
    ap.add_argument("--all", action="store_true", help="批量生成全部申万一级行业")
    args = ap.parse_args()
    a, b = (int(x) for x in args.years.split("-"))
    years = list(range(a, b + 1))

    if args.all:
        base = Path(os.environ.get("COCKPIT_DIR", "~/Desktop/TradeSystem_macOS20260119")).expanduser()
        level = "sw1" if SECTOR_STD == "申万一级" else "sw2"
        outdir = base / "data_lake" / "export" / f"industry_deep_reports_{level}"
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"[取数] 申万二级行业 × {len(years)} 年报 + 最新季度 → changsha ...", file=sys.stderr)
        sectors = get_sectors()
        data = fetch(sectors, years)
        ok, fail = 0, 0
        for s in sectors:
            try:
                r = report(s, years, data=data)
                (outdir / f"{s}_深度分析.md").write_text(r, encoding="utf-8")
                print(f"[ok] {s}", file=sys.stderr)
                ok += 1
            except Exception as e:
                print(f"[fail] {s}: {e}", file=sys.stderr)
                fail += 1
        print(f"\n完成：成功 {ok} 个，失败 {fail} 个 → {outdir}", file=sys.stderr)
    else:
        if not args.sector or args.sector not in get_sectors():
            print(f"未知行业，可选：{get_sectors()}", file=sys.stderr)
            sys.exit(2)
        print(report(args.sector, years))
