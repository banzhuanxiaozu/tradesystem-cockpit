#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
行业基本面周期分析 —— 按财务分析 Skill 的方法论组装（最终版）。

方法来源（全部出自 skill 的 references/，非自造）：
  1) 五维子周期  —— stereo-framework.md §四《中观全行业参照系》：
     景气度（增速、增长阶段）/ 资本回报 / 债务周期 / 库存周期 / 资本开支周期；
     "重点是追踪拐点/加速点/转折点，而非静态水平"。
  2) 拐点证据链  —— probabilistic-view.md 的领先滞后(Granger) + signal_engine 的
     10 条留出验证信号：先行(合同负债/capex) → 同步(营收) → 滞后(存货/应收/现金流)。
  3) 双参照系    —— probabilistic-view.md §五 + comprehensive-analysis.md：
     自身历史分位(分布百分位) + 同业分位(31 行业横截面)，"两者结合构成完整双参照系"。
  4) 扩张/收缩   —— methodology.md 场景3：下行期扩表=逆周期扩张；顶点扩表=追涨；
     谷底扩表=布局下一轮。

数据：长沙服务器 profeto_cleaned.fin_account，按申万一级行业聚合（SSH，无需 API Key）。

用法：
  python3 industry_fundamental_cycle.py --sectors 电子,煤炭,食品饮料
  python3 industry_fundamental_cycle.py --detail   # 每个维度给证据
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

# skill 引擎（德尔塔层：增量核算 + 突变年）
SKILL_BASE = Path(os.environ.get(
    "FINANCIAL_SKILL_BASE",
    "/Users/xuefengyuan/Downloads/财务分析Skill对外发布_20260814_v3/financial-analysis-skills",
))
sys.path.insert(0, str(SKILL_BASE / "financial-delta-analysis" / "scripts"))
sys.path.insert(0, str(SKILL_BASE / "financial-delta-analysis" / "scripts" / "lib"))
from lib import delta_engine                                   # noqa: E402
from scan_company import scan_self, compute_yoy_delta          # noqa: E402

SSH_HOST = os.environ.get("PROFETO_SSH_HOST", "changsha")
SSH_PORT = os.environ.get("PROFETO_SSH_PORT", "20002")
PG_USER = os.environ.get("PROFETO_PG_USER", "kgvalue")
PG_DB = os.environ.get("PROFETO_PG_DB", "profeto_cleaned")

# 五维所需科目（含德尔塔层：资产/负债/权益端关键科目）
ACCOUNTS: list[str] = [
    # 资产端
    "货币资金", "交易性金融资产", "应收票据", "应收账款", "预付款项",
    "其他应收款", "存货", "长期股权投资", "固定资产", "在建工程",
    "无形资产", "商誉", "资产总计",
    # 负债端
    "短期借款", "应付票据", "应付账款", "合同负债", "长期借款",
    "应付债券", "一年内到期的非流动负债", "租赁负债", "负债合计",
    # 权益端
    "实收资本(或股本)", "资本公积", "未分配利润", "少数股东权益", "所有者权益合计",
    # 利润表
    "营业总收入", "营业收入", "营业成本", "净利润",
    "销售费用", "管理费用", "财务费用", "研发费用",
    # 现金流
    "经营活动产生的现金流量净额", "投资活动产生的现金流量净额",
    "筹资活动产生的现金流量净额",
    "购建固定资产、无形资产和其他长期资产支付的现金",
]

SW_L1_SECTORS: list[str] = [
    "农林牧渔", "基础化工", "钢铁", "有色金属", "电子", "家用电器",
    "食品饮料", "纺织服饰", "轻工制造", "医药生物", "公用事业", "交通运输",
    "房地产", "商贸零售", "社会服务", "综合", "建筑材料", "建筑装饰",
    "电力设备", "国防军工", "计算机", "传媒", "通信", "银行",
    "非银金融", "汽车", "机械设备", "煤炭", "石油石化", "环保", "美容护理",
]

# 行业口径：默认申万二级（可用环境变量 SECTOR_STD=申万一级 切回）
SECTOR_STD = os.environ.get("SECTOR_STD", "申万二级")

# 金融行业：杠杆/库存/资本开支维度不适用（skill 边界）
FINANCIAL_SECTORS = {
    "银行", "非银金融",  # 一级
    "国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ",  # 二级银行
    "证券Ⅱ", "保险Ⅱ", "多元金融",  # 二级非银
}


def get_sectors(min_companies: int = 10) -> list[str]:
    """获取当前口径下的行业列表（默认申万二级，过滤公司数过少的历史重复项）。"""
    if SECTOR_STD == "申万一级":
        return SW_L1_SECTORS
    sql = (
        "SELECT sector FROM (SELECT sector, count(DISTINCT companycode) n "
        "FROM basic_sector WHERE sector_std='申万二级' GROUP BY sector) t "
        f"WHERE n >= {min_companies} ORDER BY sector"
    )
    return [x.strip() for x in ssh_query(sql).strip().split("\n") if x.strip()]

INDEX_SECTOR_MAP: dict[str, tuple[str, str]] = {
    "36": ("上证主要消费", "食品饮料"), "68": ("上证自然资源", "有色金属"),
    "811": ("中证细分有色金属", "有色金属"), "813": ("中证细分化工", "基础化工"),
    "814": ("中证细分医药", "医药生物"), "815": ("中证细分食品饮料", "食品饮料"),
    "819": ("中证申万有色金属", "有色金属"), "827": ("中证环保", "环保"),
    "913": ("沪深300医药卫生", "医药生物"), "932": ("中证主要消费", "食品饮料"),
    "933": ("中证医药卫生", "医药生物"), "941": ("中证内地新能源", "电力设备"),
    "948": ("中证内地地产", "房地产"), "949": ("中证农业", "农林牧渔"),
    "977": ("中证内地低碳", "电力设备"), "991": ("中证全指医药卫生", "医药生物"),
    "992": ("中证全指金融地产", "银行"), "993": ("中证全指信息技术", "电子"),
    "685": ("上证科创板芯片", "电子"), "689": ("上证科创板新材料", "基础化工"),
    "692": ("上证科创板新能源", "电力设备"), "399264": ("创业板软件", "计算机"),
    "399266": ("创业板新能源", "电力设备"), "399395": ("国证有色金属", "有色金属"),
    "399396": ("国证食品饮料", "食品饮料"), "399437": ("国证证券龙头", "非银金融"),
    "399438": ("国证绿色电力", "公用事业"), "399441": ("国证生物医药", "医药生物"),
    "399610": ("深证TMT50", "电子"), "399808": ("中证新能源", "电力设备"),
    "399965": ("中证800地产", "房地产"), "399966": ("中证800证券保险", "非银金融"),
    "399967": ("中证军工", "国防军工"), "399971": ("中证传媒", "传媒"),
    "399973": ("中证国防", "国防军工"), "399975": ("中证全指证券", "非银金融"),
    "399976": ("中证新能源汽车", "电力设备"), "399986": ("中证银行", "银行"),
    "399987": ("中证酒", "食品饮料"), "399989": ("中证医疗", "医药生物"),
    "399995": ("中证基建工程", "建筑装饰"), "399998": ("中证煤炭", "煤炭"),
    "930606": ("中证钢铁", "钢铁"), "930641": ("中证中药", "医药生物"),
    "930651": ("中证计算机主题", "计算机"), "930652": ("中证电子", "电子"),
    "930653": ("中证食品饮料", "食品饮料"), "930697": ("中证全指家电", "家用电器"),
    "930708": ("中证有色金属", "有色金属"), "930713": ("中证人工智能", "计算机"),
    "931009": ("中证全指建筑材料", "建筑材料"), "931066": ("中证军工龙头", "国防军工"),
    "931079": ("中证5G通信", "通信"), "931151": ("中证光伏产业", "电力设备"),
    "931152": ("中证创新药", "医药生物"), "931160": ("中证全指通信设备", "通信"),
    "931494": ("中证消费电子", "电子"), "931594": ("中证卫星产业", "国防军工"),
    "931719": ("中证电池", "电力设备"), "931743": ("中证半导体材料设备", "电子"),
    "931865": ("中证半导体产业", "电子"), "931994": ("中证电网设备", "电力设备"),
    "980017": ("国证半导体芯片", "电子"), "H30007": ("中证芯片产业", "电子"),
    "H30184": ("中证全指半导体", "电子"), "H30217": ("中证全指医疗器械", "医药生物"),
}


class DataError(RuntimeError):
    pass


def ssh_query(sql: str, timeout: int = 180) -> str:
    cmd = [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        "-p", SSH_PORT, SSH_HOST,
        f"docker exec -i kg-value-pg psql -U {PG_USER} -d {PG_DB} -t -A -F $'\\t'",
    ]
    proc = subprocess.run(cmd, input=sql, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise DataError(f"服务器查询失败: {proc.stderr.strip()[:300]}")
    return proc.stdout


def latest_report_date() -> str:
    """服务器上最新可用报告期（如 2026-03-31）。"""
    out = ssh_query("SELECT max(reportdate) FROM fin_account WHERE type_='raw' AND parent='0'")
    d = out.strip()
    if not d:
        raise DataError("无法获取最新报告期")
    return d.split("\t")[0].strip()


def same_quarter_last_year(date: str) -> str:
    """去年同期（同月同日，年份-1）。"""
    return f"{int(date[:4]) - 1}{date[4:]}"


def quarter_label(date: str) -> str:
    """报告期 → 季度标签（如 2026-03-31 → 2026Q1）。"""
    q = {"03": "Q1", "06": "Q2", "09": "Q3", "12": "Q4"}.get(date[5:7], "Q?")
    return f"{date[:4]}{q}"


def fetch_industries(sectors: list[str], years: list[int]) -> tuple[dict[str, dict[str, dict[str, float]]], str]:
    """拉取年报(12-31) + 最新季度 + 去年同期。

    返回 ({sector: {reportdate: {account: value}}}, latest_date)。
    """
    latest = latest_report_date()
    prev_q = same_quarter_last_year(latest)
    dates = sorted({f"{y}-12-31" for y in years} | {latest, prev_q})
    sector_list = ", ".join(f"'{s}'" for s in sectors)
    account_list = ", ".join(f"'{a}'" for a in ACCOUNTS)
    dates_list = ", ".join(f"'{d}'" for d in dates)
    sql = (
        "SELECT s.sector, f.reportdate, f.account, sum(f.value) "
        "FROM fin_account f JOIN basic_sector s ON f.companycode = s.companycode "
        f"WHERE s.sector_std = '{SECTOR_STD}' AND s.sector IN ({sector_list}) "
        "AND f.type_ = 'raw' AND f.parent = '0' "
        f"AND f.reportdate IN ({dates_list}) AND f.account IN ({account_list}) "
        "GROUP BY s.sector, f.reportdate, f.account"
    )
    out: dict[str, dict[str, dict[str, float]]] = {s: {} for s in sectors}
    for line in ssh_query(sql).strip().split("\n"):
        p = [c.strip() for c in line.split("\t")]
        if len(p) < 4:
            continue
        sector, rdate, acct, v = p[0], p[1], p[2], p[3]
        if sector not in out:
            continue
        try:
            out[sector].setdefault(rdate, {})[acct] = float(v)
        except ValueError:
            continue
    return out, latest


# ── 工具 ──────────────────────────────────────────────────────────────────

def _yoy(cur: float | None, prev: float | None) -> float | None:
    if cur is None or prev is None or prev == 0:
        return None
    return cur / prev - 1.0


def _pctile(value: float, values: list[float]) -> float | None:
    """value 在 values 中的分位（0~1，越大越靠前）"""
    if value is None or not values:
        return None
    return sum(1 for v in values if v <= value) / len(values)


def _series_by_year(data: dict[str, dict[str, float]], account: str) -> dict[int, float]:
    return {int(y): d[account] for y, d in data.items() if account in d}


def _trend(series: dict[int, float], window: int = 2) -> str:
    """近 window 年 vs 前 window 年：上移/下移/平稳"""
    ys = sorted(series.keys())
    if len(ys) < window * 2:
        return "数据不足"
    recent = sum(series[y] for y in ys[-window:]) / window
    base = sum(series[y] for y in ys[-window*2:-window]) / window
    if base == 0:
        return "平稳"
    diff = (recent - base) / abs(base)
    if diff > 0.03:
        return "上移"
    if diff < -0.03:
        return "下移"
    return "平稳"


# ── 五维分析 ──────────────────────────────────────────────────────────────

def analyze_industry(name: str, data: dict[str, dict[str, float]], peers: dict[str, Any], latest_date: str) -> dict[str, Any]:
    """对一个行业做五维 + 拐点分析。

    当前状态用最新报告期（如 2026-03-31）同比去年同期；历史/演变用年报 12-31。
    """
    annual = sorted(d for d in data if d.endswith("-12-31"))
    prev_q = same_quarter_last_year(latest_date)
    d = data.get(latest_date, {})
    dp = data.get(prev_q, {})

    rev = d.get("营业总收入") or d.get("营业收入")
    rev_p = dp.get("营业总收入") or dp.get("营业收入")
    np_ = d.get("净利润")
    np_p = dp.get("净利润")
    inv, inv_p = d.get("存货"), dp.get("存货")
    ar, ar_p = d.get("应收账款"), dp.get("应收账款")
    cl, cl_p = d.get("合同负债"), dp.get("合同负债")
    capex = d.get("购建固定资产、无形资产和其他长期资产支付的现金")
    capex_p = dp.get("购建固定资产、无形资产和其他长期资产支付的现金")
    cfo = d.get("经营活动产生的现金流量净额")
    debt = (d.get("短期借款") or 0) + (d.get("长期借款") or 0)
    debt_p = (dp.get("短期借款") or 0) + (dp.get("长期借款") or 0)

    rev_yoy = _yoy(rev, rev_p)
    np_yoy = _yoy(np_, np_p)
    inv_yoy = _yoy(inv, inv_p)
    ar_yoy = _yoy(ar, ar_p)
    cl_yoy = _yoy(cl, cl_p)
    capex_yoy = _yoy(capex, capex_p)
    debt_yoy = _yoy(debt, debt_p)
    margin = (np_ / rev) if (rev and np_ is not None) else None

    # 年报历史序列（用于分位 + 图表）
    rev_yoy_by_year: dict[str, float] = {}
    debt_yoy_by_year: dict[str, float] = {}
    inv_yoy_by_year: dict[str, float] = {}
    margin_by_year: dict[str, float] = {}
    capex_int_by_year: dict[str, float] = {}
    for i, dt in enumerate(annual):
        dd = data[dt]
        r = dd.get("营业总收入") or dd.get("营业收入")
        n = dd.get("净利润")
        if r and n is not None:
            margin_by_year[dt[:4]] = n / r
        c = dd.get("购建固定资产、无形资产和其他长期资产支付的现金")
        if r and c is not None:
            capex_int_by_year[dt[:4]] = c / r
        if i > 0:
            dd0 = data[annual[i - 1]]
            r0 = dd0.get("营业总收入") or dd0.get("营业收入")
            g = _yoy(r, r0)
            if g is not None:
                rev_yoy_by_year[dt[:4]] = g
            dbt1 = (dd.get("短期借款") or 0) + (dd.get("长期借款") or 0)
            dbt0 = (dd0.get("短期借款") or 0) + (dd0.get("长期借款") or 0)
            g2 = _yoy(dbt1, dbt0)
            if g2 is not None:
                debt_yoy_by_year[dt[:4]] = g2
            i1, i0 = dd.get("存货"), dd0.get("存货")
            g3 = _yoy(i1, i0)
            if g3 is not None:
                inv_yoy_by_year[dt[:4]] = g3

    rev_yoy_hist = list(rev_yoy_by_year.values())
    margin_hist = list(margin_by_year.values())
    debt_yoy_hist = list(debt_yoy_by_year.values())
    inv_yoy_hist = list(inv_yoy_by_year.values())
    capex_int_hist = list(capex_int_by_year.values())

    dims: dict[str, dict[str, Any]] = {}

    # ── 1. 景气度（营收增速 + 增长阶段 + 双参照系，用最新季度同比）──
    if rev_yoy is not None:
        prev_rev_yoy = rev_yoy_hist[-1] if rev_yoy_hist else None
        if rev_yoy > 0 and (prev_rev_yoy is None or prev_rev_yoy <= 0):
            stage = "反转向上（刚启动）"
        elif rev_yoy < 0 and (prev_rev_yoy is None or prev_rev_yoy > 0):
            stage = "见顶回落"
        elif rev_yoy > 0 and prev_rev_yoy is not None and rev_yoy > prev_rev_yoy:
            stage = "扩张（加速）"
        elif rev_yoy > 0:
            stage = "扩张（减速，中后段）"
        elif rev_yoy < 0 and prev_rev_yoy is not None and rev_yoy > prev_rev_yoy:
            stage = "下行（跌幅收窄，接近底部）"
        else:
            stage = "下行（走弱）"
        own_pct = _pctile(rev_yoy, rev_yoy_hist)
        peer_pct = peers.get("rev_yoy_pct", {}).get(name)
        dims["景气度"] = {"stage": stage, "rev_yoy": rev_yoy, "own_pct": own_pct, "peer_pct": peer_pct}
    else:
        dims["景气度"] = {"stage": "数据不足", "rev_yoy": None, "own_pct": None, "peer_pct": None}

    # ── 2. 资本回报（净利率中枢 + 双参照系）──
    if margin is not None and len(margin_hist) >= 4:
        margin_trend = _trend(margin_by_year)
        own_pct = _pctile(margin, margin_hist)
        peer_pct = peers.get("margin_pct", {}).get(name)
        dims["资本回报"] = {"stage": f"净利率中枢{margin_trend}", "margin": margin, "own_pct": own_pct, "peer_pct": peer_pct}
    else:
        dims["资本回报"] = {"stage": "数据不足", "margin": margin, "own_pct": None, "peer_pct": None}

    # ── 3. 债务周期 ──
    if name in FINANCIAL_SECTORS:
        dims["债务周期"] = {"stage": "金融行业（另有口径）", "debt_yoy": None, "own_pct": None, "peer_pct": None}
    elif debt_yoy is not None:
        if debt_yoy > 0.05:
            dims["债务周期"] = {"stage": "加杠杆（在借钱）", "debt_yoy": debt_yoy,
                              "own_pct": _pctile(debt_yoy, debt_yoy_hist), "peer_pct": peers.get("debt_yoy_pct", {}).get(name)}
        elif debt_yoy < -0.05:
            dims["债务周期"] = {"stage": "去杠杆（在还债）", "debt_yoy": debt_yoy,
                              "own_pct": _pctile(debt_yoy, debt_yoy_hist), "peer_pct": peers.get("debt_yoy_pct", {}).get(name)}
        else:
            dims["债务周期"] = {"stage": "杠杆平稳", "debt_yoy": debt_yoy,
                              "own_pct": _pctile(debt_yoy, debt_yoy_hist), "peer_pct": peers.get("debt_yoy_pct", {}).get(name)}
    else:
        dims["债务周期"] = {"stage": "数据不足", "debt_yoy": None, "own_pct": None, "peer_pct": None}

    # ── 4. 库存周期 ──
    if name in FINANCIAL_SECTORS:
        dims["库存周期"] = {"stage": "金融行业（无存货概念）", "inv_yoy": None, "own_pct": None, "peer_pct": None}
    elif inv_yoy is not None and rev_yoy is not None:
        if inv_yoy > rev_yoy + 0.10:
            dims["库存周期"] = {"stage": "被动累库（警惕滞销）", "inv_yoy": inv_yoy, "rev_yoy": rev_yoy,
                              "own_pct": _pctile(inv_yoy, inv_yoy_hist), "peer_pct": peers.get("inv_yoy_pct", {}).get(name)}
        elif inv_yoy < 0:
            dims["库存周期"] = {"stage": "去库（存货在下降）", "inv_yoy": inv_yoy, "rev_yoy": rev_yoy,
                              "own_pct": _pctile(inv_yoy, inv_yoy_hist), "peer_pct": peers.get("inv_yoy_pct", {}).get(name)}
        elif rev_yoy > inv_yoy:
            dims["库存周期"] = {"stage": "健康（营收涨得比存货快）", "inv_yoy": inv_yoy, "rev_yoy": rev_yoy,
                              "own_pct": _pctile(inv_yoy, inv_yoy_hist), "peer_pct": peers.get("inv_yoy_pct", {}).get(name)}
        else:
            dims["库存周期"] = {"stage": "主动补库（暂健康）", "inv_yoy": inv_yoy, "rev_yoy": rev_yoy,
                              "own_pct": _pctile(inv_yoy, inv_yoy_hist), "peer_pct": peers.get("inv_yoy_pct", {}).get(name)}
    else:
        dims["库存周期"] = {"stage": "数据不足", "inv_yoy": None, "own_pct": None, "peer_pct": None}

    # ── 5. 资本开支周期 ──
    if capex is not None and rev is not None and len(capex_int_hist) >= 4:
        capex_int = capex / rev
        own_pct = _pctile(capex_int, capex_int_hist)
        peer_pct = peers.get("capex_int_pct", {}).get(name)
        if capex_yoy is not None and capex_yoy > 0.15:
            stage = "扩产（capex 在加大）"
        elif capex_yoy is not None and capex_yoy < -0.15:
            stage = "收缩（capex 在减少）"
        else:
            stage = "平稳"
        if own_pct is not None and own_pct > 0.8:
            stage += "，处于历史高位"
        dims["资本开支"] = {"stage": stage, "capex_int": capex_int, "own_pct": own_pct, "peer_pct": peer_pct}
    else:
        dims["资本开支"] = {"stage": "数据不足", "capex_int": None, "own_pct": None, "peer_pct": None}

    # ── 拐点证据链（先行→同步→滞后）──
    leading, sync, lagging = [], [], []
    if cl_yoy is not None and cl_yoy > 0.15:
        leading.append(f"合同负债↑{cl_yoy*100:.0f}%（需求先行）")
    elif cl_yoy is not None and cl_yoy < -0.15:
        leading.append(f"合同负债↓{cl_yoy*100:.0f}%（需求走弱）")
    if capex_yoy is not None and capex_yoy > 0.15:
        leading.append(f"capex↑{capex_yoy*100:.0f}%（扩产启动）")
    if rev_yoy is not None:
        sync.append(f"营收增速 {rev_yoy*100:+.1f}%")
    if inv_yoy is not None and rev_yoy is not None and inv_yoy > rev_yoy + 0.10:
        lagging.append("存货被动累库")
    if ar_yoy is not None and rev_yoy is not None and ar_yoy > rev_yoy + 0.10:
        lagging.append(f"应收增速{ar_yoy*100:.0f}% 快于营收（垫款）")
    if cfo is not None and np_ is not None and np_ > 0 and cfo / np_ < 1:
        lagging.append("经营现金流 < 净利润（利润含金量不足）")

    verdict = _turning_verdict(rev_yoy, leading, lagging)

    # 图表序列（年报 + 最新季度点）
    stage_map = _evolution(data, [int(a[:4]) for a in annual])
    chart_years = [a[:4] for a in annual] + [quarter_label(latest_date)]
    q_rev = rev_yoy
    q_margin = margin
    q_debt = debt_yoy
    q_inv = inv_yoy
    q_capex = (capex / rev) if (capex and rev) else None

    def _p1(v):
        return round(v * 100, 1) if v is not None else None

    q_label = quarter_label(latest_date)
    series = {
        "years": chart_years,
        "rev_yoy": [_p1(rev_yoy_by_year[y]) if y in rev_yoy_by_year else (_p1(q_rev) if y == q_label else None) for y in chart_years],
        "margin": [_p1(margin_by_year[y]) if y in margin_by_year else (_p1(q_margin) if y == q_label else None) for y in chart_years],
        "debt_yoy": [_p1(debt_yoy_by_year[y]) if y in debt_yoy_by_year else (_p1(q_debt) if y == q_label else None) for y in chart_years],
        "inv_yoy": [_p1(inv_yoy_by_year[y]) if y in inv_yoy_by_year else (_p1(q_inv) if y == q_label else None) for y in chart_years],
        "capex_int": [_p1(capex_int_by_year[y]) if y in capex_int_by_year else (_p1(q_capex) if y == q_label else None) for y in chart_years],
        "stage": [stage_map.get(y, "") for y in chart_years],
    }

    return {
        "name": name, "dims": dims,
        "turning": {"verdict": verdict, "leading": leading, "sync": sync, "lagging": lagging},
        "evolution": stage_map,
        "series": series,
        "latest_date": latest_date,
    }


def _turning_verdict(rev_yoy: float | None, leading: list[str], lagging: list[str]) -> str:
    has_lead = len(leading) > 0 and any("↑" in s or "先行" in s for s in leading)
    has_lag_bad = len(lagging) > 0
    if rev_yoy is None:
        return "数据不足"
    if rev_yoy > 0:
        if has_lead and not has_lag_bad:
            return "扩张，证据链完整（先行+同步+滞后都健康）"
        if has_lag_bad:
            return "扩张但有滞后预警（见顶前兆，盯存货/应收/现金流）"
        return "扩张（同步确认，先行信号不显著）"
    else:
        if has_lead:
            return "底部信号（先行回暖，但营收尚未转正，等待同步确认）"
        if has_lag_bad:
            return "下行确认（同步+滞后一致走弱）"
        return "下行（营收为负，滞后信号暂未明显恶化）"


def _evolution(data: dict[str, dict[str, float]], years: list[int]) -> dict[str, str]:
    """景气度逐年阶段（年报口径，用于演变路径）。"""
    annual = sorted(d for d in data if d.endswith("-12-31"))
    rev_yoy: dict[str, float] = {}
    for i in range(1, len(annual)):
        r1 = data[annual[i]].get("营业总收入") or data[annual[i]].get("营业收入")
        r0 = data[annual[i-1]].get("营业总收入") or data[annual[i-1]].get("营业收入")
        g = _yoy(r1, r0)
        if g is not None:
            rev_yoy[annual[i][:4]] = g
    ys = [d[:4] for d in annual]
    stages: dict[str, str] = {}
    for i, y in enumerate(ys):
        g = rev_yoy.get(y)
        if g is None:
            continue
        gp = rev_yoy.get(ys[i-1]) if i > 0 else None
        if gp is None:
            stages[y] = "扩张" if g > 0 else "下行"
        elif g > 0 and gp <= 0:
            stages[y] = "反转向上"
        elif g < 0 and gp > 0:
            stages[y] = "见顶"
        elif g > 0:
            stages[y] = "扩张"
        else:
            stages[y] = "下行"
    return stages


def _evo_path(stages: dict[str, str]) -> str:
    segs: list[list] = []
    for y in sorted(stages.keys()):
        if segs and segs[-1][0] == stages[y]:
            segs[-1][2] = y
        else:
            segs.append([stages[y], y, y])
    return " → ".join(f"{p}（{s}-{e}）" if s != e else f"{p}（{s}）" for p, s, e in segs)


# ── 德尔塔层（增量核算 + 突变年 + Δ组合 → 变化故事）──────────────────────

def _to_records(data: dict[str, dict[str, float]], annual_only: bool = True) -> list[dict]:
    """把 {reportdate: {account: value}} 转成 skill 引擎 records 格式。"""
    dates = [d for d in sorted(data) if (not annual_only) or d.endswith("-12-31")]
    return [
        {"reportdate": d,
         "data": {"asset": [{"account": a, "value": v} for a, v in data[d].items()]}}
        for d in dates
    ]


def _delta_of(rows: list[dict], account: str) -> float:
    for r in rows:
        if r["account"] == account:
            return r["delta"]
    return None


def _stage_story(stage: str, sd: dict) -> str:
    """单阶段的紧凑 Δ 故事。"""
    uses = sd.get("asset_uses", [])
    liab = sd.get("liab_sources", [])
    eq = sd.get("equity_sources", [])
    yi = 1e8
    d_fa = (_delta_of(uses, "固定资产") or 0) + (_delta_of(uses, "在建工程") or 0)
    d_inv = _delta_of(uses, "存货") or 0
    d_ar = _delta_of(uses, "应收账款") or 0
    d_cash = _delta_of(uses, "货币资金") or 0
    d_debt = (_delta_of(liab, "短期借款") or 0) + (_delta_of(liab, "长期借款") or 0)
    d_cl = _delta_of(liab, "合同负债") or 0
    parts = []
    if d_fa > 0:
        parts.append(f"扩产{d_fa/yi:+.0f}亿")
    if d_inv != 0:
        parts.append(f"存货{d_inv/yi:+.0f}亿")
    if d_ar > 0:
        parts.append(f"应收{d_ar/yi:+.0f}亿")
    if d_cash > 0:
        parts.append(f"囤现金{d_cash/yi:+.0f}亿")
    if d_debt > 0:
        parts.append(f"借款{d_debt/yi:+.0f}亿")
    elif d_debt < 0:
        parts.append(f"还债{d_debt/yi:+.0f}亿")
    if d_cl != 0:
        parts.append(f"合同负债{d_cl/yi:+.0f}亿")
    return "、".join(parts) if parts else "无重大变动"


def delta_story(name: str, data: dict[str, dict[str, float]], years: list[int], latest: str) -> dict[str, Any]:
    """德尔塔层：总账 + 逐周期分拆（增量核算 + 突变年 + Δ组合）+ 最新季度。"""
    records = _to_records(data)
    start, end = f"{years[0]}-12-31", f"{years[-1]}-12-31"
    delta = delta_engine.analyze_sources_uses(records, start, end)
    anomalies = scan_self(compute_yoy_delta(records))

    uses = delta.get("asset_uses", [])
    liab = delta.get("liab_sources", [])
    eq = delta.get("equity_sources", [])

    yi = 1e8
    top_uses = [u for u in uses if u["account"] not in ("资产总计",)][:6]
    top_sources = ([u for u in liab if u["account"] != "负债合计"]
                   + [u for u in eq if u["account"] != "所有者权益合计"])
    top_sources.sort(key=lambda x: -abs(x["delta"]))
    top_sources = top_sources[:6]

    d_fa = (_delta_of(uses, "固定资产") or 0) + (_delta_of(uses, "在建工程") or 0)
    d_retained = _delta_of(eq, "未分配利润") or 0
    d_debt = (_delta_of(liab, "短期借款") or 0) + (_delta_of(liab, "长期借款") or 0) + (_delta_of(liab, "应付债券") or 0)
    d_ar = _delta_of(uses, "应收账款") or 0
    d_inv = _delta_of(uses, "存货") or 0
    d_ap = (_delta_of(liab, "应付账款") or 0) + (_delta_of(liab, "应付票据") or 0)
    d_cash = _delta_of(uses, "货币资金") or 0

    combos: list[str] = []
    if d_fa > 0 and d_debt > 0:
        combos.append(f"融资扩产（扩产{d_fa/yi:.0f}亿+借款{d_debt/yi:.0f}亿）")
    if d_fa > 0 and d_retained > 0:
        combos.append(f"内生扩产（扩产{d_fa/yi:.0f}亿+留存{d_retained/yi:.0f}亿）")
    if d_ar > 0 and d_inv > 0:
        combos.append(f"垫款+备货（应收{d_ar/yi:.0f}亿、存货{d_inv/yi:.0f}亿）")
    if d_ap > 0:
        combos.append(f"占上游{d_ap/yi:.0f}亿")
    if d_cash > 0:
        combos.append(f"囤现金{d_cash/yi:.0f}亿")
    if not combos:
        combos.append("无明显 Δ 组合特征")

    total_sources = delta.get("total_sources") or 0
    retained_ratio = d_retained / total_sources if total_sources else 0
    debt_ratio = d_debt / total_sources if total_sources else 0
    if retained_ratio >= 0.30:
        config = "内生积累型"
    elif debt_ratio >= 0.30:
        config = "杠杆驱动型"
    else:
        config = "平衡型"

    # ── 逐周期分拆（每个阶段各自的 Δ 故事）──
    stages = _evolution(data, years)  # {year_str: stage}
    stage_segments: list[list] = []
    for y in sorted(stages.keys()):
        if stage_segments and stage_segments[-1][0] == stages[y]:
            stage_segments[-1][2] = y
        else:
            stage_segments.append([stages[y], y, y])

    stage_rows = []
    for st, sy, ey in stage_segments:
        prev_year = int(sy) - 1
        if prev_year < years[0]:
            continue
        sd = delta_engine.analyze_sources_uses(records, f"{prev_year}-12-31", f"{ey}-12-31")
        stage_rows.append({
            "stage": st, "start": sy, "end": ey,
            "story": _stage_story(st, sd),
        })

    # ── 最新季度 Δ（资产负债表快照：上年末 → 最新季度，如 2025-12-31 → 2026-03-31）──
    latest_q_story = None
    prev_year_end = f"{int(latest[:4]) - 1}-12-31"
    if latest in data and prev_year_end in data:
        full_records = _to_records(data, annual_only=False)
        q_delta = delta_engine.analyze_sources_uses(full_records, prev_year_end, latest)
        latest_q_story = _stage_story(f"最新季度({quarter_label(latest)})", q_delta)

    return {
        "identity": {
            "d_assets": delta.get("total_uses"), "d_liab": delta.get("total_liab"),
            "d_equity": delta.get("total_equity"),
            "diff": delta.get("identity_diff"), "ok": delta.get("identity_ok"),
        },
        "top_uses": [(u["account"], u["delta"]) for u in top_uses],
        "top_sources": [(u["account"], u["delta"]) for u in top_sources],
        "combos": combos,
        "config": config,
        "anomalies": [{"year": a["year"], "account": a["account"], "delta_yi": a["delta_yi"], "z": a["z"]} for a in anomalies[:8]],
        "stages": stage_rows,
        "latest_q_story": latest_q_story,
        "latest_date": latest,
    }


# ── 输出 ──────────────────────────────────────────────────────────────────

def render(results: dict[str, dict[str, Any]]) -> str:
    latest_dates = {r.get("latest_date") for r in results.values() if r.get("latest_date")}
    latest_note = f"数据截至 {sorted(latest_dates)[-1]}" if latest_dates else ""
    lines = ["# 行业基本面周期（五维 · skill 方法论）", f"> {latest_note}（当前状态用最新季度同比，历史演变用年报）", ""]
    for name in sorted(results.keys()):
        r = results[name]
        lines.append(f"## {name}")
        for dim, info in r["dims"].items():
            stage = info.get("stage", "—")
            pcts = []
            if info.get("own_pct") is not None:
                pcts.append(f"自身分位{info['own_pct']*100:.0f}%")
            if info.get("peer_pct") is not None:
                pcts.append(f"同业分位{info['peer_pct']*100:.0f}%")
            extra = ""
            if dim == "景气度" and info.get("rev_yoy") is not None:
                extra = f"（营收增速{info['rev_yoy']*100:+.1f}%；{' '.join(pcts)}）"
            elif dim == "资本回报" and info.get("margin") is not None:
                extra = f"（净利率{info['margin']*100:.1f}%；{' '.join(pcts)}）"
            elif dim == "债务周期" and info.get("debt_yoy") is not None:
                extra = f"（有息负债增速{info['debt_yoy']*100:+.1f}%；{' '.join(pcts)}）"
            elif dim == "库存周期" and info.get("inv_yoy") is not None:
                extra = f"（存货增速{info['inv_yoy']*100:+.1f}%；{' '.join(pcts)}）"
            elif dim == "资本开支" and info.get("capex_int") is not None:
                extra = f"（capex/营收{info['capex_int']*100:.1f}%；{' '.join(pcts)}）"
            lines.append(f"- {dim}：{stage}{extra}")
        t = r["turning"]
        lines.append(f"- 拐点判断：{t['verdict']}")
        if t["leading"]:
            lines.append(f"  · 先行：{'；'.join(t['leading'])}")
        if t["sync"]:
            lines.append(f"  · 同步：{'；'.join(t['sync'])}")
        if t["lagging"]:
            lines.append(f"  · 滞后：{'；'.join(t['lagging'])}")
        lines.append(f"- 景气度演变：{_evo_path(r['evolution'])}")
        if "delta" in r:
            d = r["delta"]
            ident = d["identity"]
            yi = 1e8
            ident_txt = (f"Δ资产{ident['d_assets']/yi:.0f}亿 = Δ负债{ident['d_liab']/yi:.0f}亿 + Δ权益{ident['d_equity']/yi:.0f}亿"
                         + (" ✓闭合" if ident["ok"] else " ⚠️"))
            lines.append(f"- 变化故事（{ident_txt}）")
            lines.append(f"  · 钱从哪来：{'、'.join(f'{a}{v/yi:+.0f}亿' for a, v in d['top_sources'][:3])}")
            lines.append(f"  · 花到哪：{'、'.join(f'{a}{v/yi:+.0f}亿' for a, v in d['top_uses'][:4])}")
            lines.append(f"  · 配置类型：{d['config']}；{'；'.join(d['combos'])}")
            if d["anomalies"]:
                lines.append(f"  · 突变年：{'、'.join(f'{a['year']}年{a['account']}(z={a['z']:.1f})' for a in d['anomalies'][:4])}")
        if "delta" in r and r["delta"].get("stages"):
            _stage_cn = {"扩张": "扩张期", "下行": "下行期", "反转向上": "反转期", "见顶": "见顶期"}
            lines.append("- 逐周期分拆（Δ法）：")
            for st in r["delta"]["stages"]:
                lines.append(f"  · {_stage_cn.get(st['stage'], st['stage'])} {st['start']}-{st['end']}：{st['story']}")
        if "delta" in r and r["delta"].get("latest_q_story"):
            lines.append(f"- 最新季度（{quarter_label(r['delta']['latest_date'])}）：{r['delta']['latest_q_story']}")
        lines.append("")
    return "\n".join(lines)


def render_chart(results: dict[str, dict[str, Any]], out_path: str = "industry_cycle_chart.html") -> None:
    """生成 ECharts 五维时间序列图（像驾驶舱技术面图一样一眼看十年演变）。"""
    import json as _json
    series_by = {}
    turn_points = {}
    for name, r in results.items():
        s = r["series"]
        series_by[name] = {
            "years": s["years"],
            "rev_yoy": s["rev_yoy"], "margin": s["margin"],
            "debt_yoy": s["debt_yoy"], "inv_yoy": s["inv_yoy"], "capex_int": s["capex_int"],
        }
        # 拐点年份（反转向上/见顶）
        tp = []
        for i, st in enumerate(s["stage"]):
            if st.startswith("反转向上"):
                tp.append({"coord": [s["years"][i], s["rev_yoy"][i]], "name": "反转", "itemStyle": {"color": "#0b7285"}})
            elif st.startswith("见顶"):
                tp.append({"coord": [s["years"][i], s["rev_yoy"][i]], "name": "见顶", "itemStyle": {"color": "#b9770e"}})
        turn_points[name] = tp

    data_json = _json.dumps(series_by, ensure_ascii=False)
    tp_json = _json.dumps(turn_points, ensure_ascii=False)
    names_json = _json.dumps(sorted(series_by.keys()), ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>行业五维周期图</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
<style>
body{{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;background:#f4f6f9;color:#212529;margin:0;padding:20px}}
header{{display:flex;align-items:center;gap:16px;margin-bottom:12px}}
h1{{font-size:20px;margin:0}}
select{{padding:8px 12px;font-size:15px;border:1px solid #dee2e6;border-radius:8px;min-width:200px}}
#chart{{width:100%;height:70vh;background:#fff;border:1px solid #dee2e6;border-radius:12px}}
.legend-tip{{font-size:12px;color:#6c757d;margin-top:8px}}
</style></head>
<body>
<header><h1>行业五维周期 · 十年演变</h1>
<select id="sel"></select></header>
<div id="chart"></div>
<div class="legend-tip">景气度=营收增速；资本回报=净利率；债务=有息负债增速；库存=存货增速；资本开支=capex/营收。图中🔵反转 / 🟠见顶 标记在营收增速上。</div>
<script>
const SERIES = {data_json};
const TURNS = {tp_json};
const NAMES = {names_json};
const sel = document.getElementById('sel');
NAMES.forEach(n => {{ const o = document.createElement('option'); o.value = n; o.textContent = n; sel.appendChild(o); }});
const chart = echarts.init(document.getElementById('chart'));
function draw(name) {{
  const s = SERIES[name];
  const tp = TURNS[name] || [];
  const lines = [
    {{name:'景气度(营收增速)', type:'line', data:s.rev_yoy, smooth:true, lineStyle:{{width:2.5,color:'#1f5fa8'}}, markPoint:{{data:tp, symbolSize:44, label:{{fontSize:10}}}}}},
    {{name:'资本回报(净利率)', type:'line', data:s.margin, smooth:true, lineStyle:{{width:1.5,color:'#1e8449'}}}},
    {{name:'债务(有息负债增速)', type:'line', data:s.debt_yoy, smooth:true, lineStyle:{{width:1.5,color:'#c0392b'}}}},
    {{name:'库存(存货增速)', type:'line', data:s.inv_yoy, smooth:true, lineStyle:{{width:1.5,color:'#b9770e',type:'dashed'}}}},
    {{name:'资本开支(capex/营收)', type:'line', data:s.capex_int, smooth:true, lineStyle:{{width:1.5,color:'#6c757d'}}}}
  ];
  chart.setOption({{
    title:{{text:name+' · 五维周期演变',left:'center',textStyle:{{fontSize:16}}}},
    tooltip:{{trigger:'axis',valueFormatter:v=>v==null?'—':v+'%'}},
    legend:{{top:30}},
    grid:{{left:'5%',right:'5%',top:'18%',bottom:'8%'}},
    xAxis:{{type:'category',data:s.years,axisLabel:{{rotate:45}}}},
    yAxis:{{type:'value',name:'%',axisLabel:{{formatter:'{{value}}%'}}}},
    series:lines
  }}, true);
}}
sel.addEventListener('change', e => draw(e.target.value));
draw(NAMES[0]);
window.addEventListener('resize', () => chart.resize());
</script></body></html>"""
    Path(out_path).write_text(html, encoding="utf-8")
    print(f"[ok] 图表已生成: {out_path}", file=sys.stderr)

def run(sectors: list[str], years: list[int]) -> dict[str, dict[str, Any]]:
    print(f"[取数] {len(sectors)} 行业 × {len(years)} 年报 + 最新季度 → changsha ...", file=sys.stderr)
    data, latest = fetch_industries(sectors, years)
    prev_q = same_quarter_last_year(latest)

    # 同业分位：用最新季度同比（latest vs 去年同期）
    rev_yoy_by_sector: dict[str, float] = {}
    margin_by_sector: dict[str, float] = {}
    debt_yoy_by_sector: dict[str, float] = {}
    inv_yoy_by_sector: dict[str, float] = {}
    capex_int_by_sector: dict[str, float] = {}
    for s in sectors:
        if latest not in data[s] or prev_q not in data[s]:
            continue
        d, dp = data[s][latest], data[s][prev_q]
        r1 = d.get("营业总收入") or d.get("营业收入")
        r0 = dp.get("营业总收入") or dp.get("营业收入")
        g = _yoy(r1, r0)
        if g is not None:
            rev_yoy_by_sector[s] = g
        n = d.get("净利润")
        if r1 and n is not None:
            margin_by_sector[s] = n / r1
        dbt1 = (d.get("短期借款") or 0) + (d.get("长期借款") or 0)
        dbt0 = (dp.get("短期借款") or 0) + (dp.get("长期借款") or 0)
        g2 = _yoy(dbt1, dbt0)
        if g2 is not None:
            debt_yoy_by_sector[s] = g2
        i1, i0 = d.get("存货"), dp.get("存货")
        g3 = _yoy(i1, i0)
        if g3 is not None:
            inv_yoy_by_sector[s] = g3
        c1 = d.get("购建固定资产、无形资产和其他长期资产支付的现金")
        if r1 and c1 is not None:
            capex_int_by_sector[s] = c1 / r1
    peers = {
        "rev_yoy_pct": {s: _pctile(v, list(rev_yoy_by_sector.values())) for s, v in rev_yoy_by_sector.items()},
        "margin_pct": {s: _pctile(v, list(margin_by_sector.values())) for s, v in margin_by_sector.items()},
        "debt_yoy_pct": {s: _pctile(v, list(debt_yoy_by_sector.values())) for s, v in debt_yoy_by_sector.items()},
        "inv_yoy_pct": {s: _pctile(v, list(inv_yoy_by_sector.values())) for s, v in inv_yoy_by_sector.items()},
        "capex_int_pct": {s: _pctile(v, list(capex_int_by_sector.values())) for s, v in capex_int_by_sector.items()},
    }

    results = {}
    for s in sectors:
        if s not in data:
            continue
        results[s] = analyze_industry(s, data[s], peers, latest)
        results[s]["delta"] = delta_story(s, data[s], years, latest)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="行业基本面周期（五维 skill 方法论）")
    p.add_argument("--sectors", type=str, default=None, help="逗号分隔，默认全部")
    p.add_argument("--years", type=str, default="2015-2025")
    p.add_argument("--indices", action="store_true", help="按行业指数维度输出")
    p.add_argument("--chart", action="store_true", help="生成五维时间序列图（HTML）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.sectors:
        sectors = [s.strip() for s in args.sectors.split(",") if s.strip()]
    elif args.indices:
        sectors = sorted({sec for _, sec in INDEX_SECTOR_MAP.values()})
    else:
        sectors = get_sectors()
    start, end = (int(x) for x in args.years.split("-"))
    results = run(sectors, list(range(start, end + 1)))

    if args.chart:
        out = os.environ.get("COCKPIT_DIR", "~/Desktop/TradeSystem_macOS20260119")
        out = Path(os.path.expanduser(out)) / "data_lake" / "export" / "industry_cycle_chart.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        render_chart(results, str(out))
        return 0
    if args.indices:
        lines = ["# 行业指数基本面周期（五维）", ""]
        for code in sorted(INDEX_SECTOR_MAP.keys()):
            name, sector = INDEX_SECTOR_MAP[code]
            if sector not in results:
                continue
            r = results[sector]
            lines.append(f"## {name}（{code}）→ {sector}")
            lines.append(f"- 景气度：{r['dims']['景气度']['stage']}")
            lines.append(f"- 拐点：{r['turning']['verdict']}")
            lines.append("")
        print("\n".join(lines))
    else:
        print(render(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
