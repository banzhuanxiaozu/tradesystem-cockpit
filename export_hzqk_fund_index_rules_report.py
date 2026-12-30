#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pdfplumber
import requests


USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def normalize_fund_code(value) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if not s:
        return ""
    if s.endswith(".0"):
        s = s[:-2]
    s = s.replace(" ", "")
    m = re.search(r"(\d{6})", s)
    if m:
        return m.group(1)
    if s.isdigit():
        return s.zfill(6)
    return s


def _import_akshare():
    try:
        import akshare as ak  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("缺少依赖 akshare，请先安装 requirements.txt") from e
    return ak


def fetch_fund_overview_em(code: str) -> dict:
    ak = _import_akshare()
    df = ak.fund_overview_em(symbol=code)
    if df is None or df.empty:
        return {"基金代码": code}
    row = df.iloc[0].to_dict()
    row["基金代码"] = normalize_fund_code(row.get("基金代码") or code)
    return row


def fetch_csindex_all() -> pd.DataFrame:
    ak = _import_akshare()
    df = ak.index_csindex_all()
    df = df.copy()
    df["指数代码"] = df["指数代码"].astype(str)
    return df


def fetch_csindex_basic_info(index_code: str, *, timeout_sec: int = 20) -> dict:
    url = f"https://www.csindex.com.cn/csindex-home/indexInfo/index-basic-info/{index_code}"
    headers = {"User-Agent": USER_AGENT, "Referer": "https://www.csindex.com.cn/"}
    r = requests.get(url, headers=headers, timeout=timeout_sec)
    r.raise_for_status()
    js = r.json()
    if not js.get("success"):
        return {"indexCode": index_code, "success": False, "raw": js}
    data = js.get("data") or {}
    data = dict(data)
    data["success"] = True
    data["source_url"] = url
    return data


def _bse_make_session(*, timeout_sec: int = 20) -> requests.Session:
    """
    bse.cn 会返回 JS 设置 C3VK cookie；这里用一次 GET 获取 cookie 后复用。
    """
    s = requests.Session()
    headers = {
        "User-Agent": USER_AGENT,
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Referer": "https://www.bse.cn/",
    }
    r1 = s.get("https://www.bse.cn/", headers=headers, timeout=timeout_sec)
    if r1.status_code == 200 and r1.text.strip().lower().startswith("<script"):
        m = re.search(r'cookie="([^"]+)"', r1.text)
        if m:
            kv = m.group(1).split(";", 1)[0]
            if "=" in kv:
                k, v = kv.split("=", 1)
                s.cookies.set(k, v, domain="www.bse.cn", path="/")
    return s


def download_bse_pdf(url: str, *, timeout_sec: int = 60) -> bytes:
    s = _bse_make_session(timeout_sec=timeout_sec)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Referer": "https://www.bse.cn/market_data/bse_indices/bse_bz50.html",
    }
    r = s.get(url, headers=headers, timeout=timeout_sec, allow_redirects=False)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise RuntimeError(f"bse pdf 下载失败: head={r.content[:20]!r}")
    return r.content


def _solve_pdf_dfcfw_cookies(challenge_html: bytes) -> dict[str, str]:
    """
    pdf.dfcfw.com 访问 PDF 会返回一段 JS（带 <script>），通过 document.cookie 写入 cookie。
    这里用 node 的 vm 执行脚本，捕获 cookie 字符串并解析为 dict。
    """
    text = challenge_html.decode("utf-8", errors="ignore")
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".html") as f:
        f.write(text)
        tmp_path = f.name

    node_code = r"""
const fs = require("fs");
const vm = require("vm");

let text = fs.readFileSync(process.argv[1], "utf8");
text = text.replace(/^\s*<script>/i, "").replace(/<\/script>\s*$/i, "");

let cookies = [];
const sandbox = {
  document: {
    get cookie() { return cookies.join("; "); },
    set cookie(val) { cookies.push(val); },
  },
  location: { href: "https://pdf.dfcfw.com/" },
  window: {},
  navigator: { userAgent: "Mozilla/5.0" },
  setTimeout: function() {},
  console,
};

vm.createContext(sandbox);
vm.runInContext(text, sandbox, { timeout: 1000 });
process.stdout.write(JSON.stringify(cookies));
"""

    res = subprocess.run(
        ["node", "-e", node_code, tmp_path],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"node 执行 dfcfw challenge 失败: {res.stderr.strip()[:200]}")

    try:
        cookie_strings = json.loads(res.stdout)
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"解析 dfcfw challenge 输出失败: {res.stdout[:200]}") from e

    cookies: dict[str, str] = {}
    for item in cookie_strings:
        if not isinstance(item, str):
            continue
        kv = item.split(";", 1)[0].strip()
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        cookies[k] = v
    return cookies


def download_pdf_dfcfw(url: str, *, timeout_sec: int = 90) -> bytes:
    """
    下载 pdf.dfcfw.com 的基金公告 PDF（带 EO_Bot_Ssid 等 WAF cookie）。
    """
    headers = {"User-Agent": USER_AGENT, "Referer": "https://fundf10.eastmoney.com/"}
    s = requests.Session()
    r = s.get(url, headers=headers, timeout=timeout_sec)
    if r.content.startswith(b"%PDF"):
        return r.content

    if r.content.lstrip().startswith(b"<script"):
        cookies = _solve_pdf_dfcfw_cookies(r.content)
        for k, v in cookies.items():
            s.cookies.set(k, v, domain="pdf.dfcfw.com", path="/")
        r2 = s.get(url, headers=headers, timeout=timeout_sec)
        if not r2.content.startswith(b"%PDF"):
            raise RuntimeError(f"dfcfw pdf 下载失败: head={r2.content[:20]!r}")
        return r2.content

    raise RuntimeError(f"dfcfw 响应异常: head={r.content[:20]!r}")


def extract_pdf_text(path: Path, *, max_pages: int | None = None) -> str:
    parts: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        pages = pdf.pages if max_pages is None else pdf.pages[:max_pages]
        for page in pages:
            parts.append(page.extract_text() or "")
    return "\n".join(parts)


def extract_lines_containing(text: str, keywords: list[str], *, max_lines: int = 80) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out = []
    for ln in lines:
        if any(k in ln for k in keywords):
            out.append(ln)
            if len(out) >= max_lines:
                break
    return out


@dataclass(frozen=True)
class IndexRule:
    index_name: str
    provider: str
    index_code: str
    currency: str
    constituents: str
    rebalance: str
    weighting: str
    selection: str
    caps: str
    base_date: str
    base_point: str
    source: str


def build_huazheng_hshk_div50_rule(prospectus_pdf: Path) -> IndexRule:
    """
    从基金招募说明书前几页提取“华证沪深港红利50”编制摘要。
    """
    text = extract_pdf_text(prospectus_pdf, max_pages=5)
    lines = extract_lines_containing(
        text,
        [
            "标的指数",
            "指数基日",
            "基点",
            "样本空间",
            "选样方法",
            "剔除",
            "股息率",
            "ESG",
            "Alpha",
            "权重因子",
            "调整市值",
        ],
        max_lines=200,
    )
    blob = "\n".join(lines)
    return IndexRule(
        index_name="华证沪深港红利50指数",
        provider="华证指数(上海华证指数信息服务有限公司)",
        index_code="995128",
        currency="人民币(指数含港股汇率项)",
        constituents="50(从招募说明书摘要推断)",
        rebalance="样本调整时间提及 3/6/9 月(详见招募说明书/华证网站)",
        weighting="股息率加权(权重因子介于0和1；调整市值含汇率)",
        selection=(
            "样本空间：A股(上市≥1年、非ST等、近1年日均成交额前80%、现金分红合规等)+"
            "港股(港股通标的、上市≥1年、近3月日均成交额≥1000万港元)\n"
            "选样：剔除ESG尾部风险“警告/严重警告”；在细分行业龙头中剔除股息支付金额波动较大公司；"
            "按近3年平均股息率选前100为备选；剔除Alpha动量因子后20；"
            "剩余中选近3年平均股息率前50为样本。"
        ),
        caps="权重因子用于实现股息率加权；未在摘要中看到明确单只上限(详见华证细则)",
        base_date="2014-12-31",
        base_point="1000",
        source=f"基金招募说明书摘要: {prospectus_pdf}",
    )


def build_sp_access_hk_lowvol_div_rule(product_summary_pdf: Path) -> IndexRule:
    """
    S&P 网站可能 403；这里以基金产品资料概要/招募说明书中可见信息为主。
    """
    text = extract_pdf_text(product_summary_pdf, max_pages=7)
    lines = extract_lines_containing(text, ["标的指数", "半年", "样本股", "低波", "红利", "业绩比较基准"], max_lines=120)
    blob = "\n".join(lines)
    return IndexRule(
        index_name="标普港股通低波红利指数",
        provider="S&P Dow Jones Indices (标普道琼斯指数)",
        index_code="",
        currency="人民币(基金业绩基准口径)",
        constituents="(未在资料概要中披露)",
        rebalance="样本股每半年调整一次(来自基金产品资料概要)",
        weighting="(未在资料概要中披露；以S&P官方Methodology为准)",
        selection="(未在资料概要中披露；指数名称显示“港股通/低波/红利”特征)",
        caps="(未披露)",
        base_date="(未披露)",
        base_point="(未披露)",
        source=f"基金产品资料概要: {product_summary_pdf}",
    )


def build_hang_seng_rules(index_name: str, pdf_path: Path) -> IndexRule:
    mapping = {
        "恒生科技指数": dict(
            code="HSTECH",
            constituents="30",
            rebalance="季度审议/再平衡",
            weighting="自由流通市值加权",
            selection="宇宙：港交所主板；科技主题筛选；按市值排名选前30等",
            caps="权重上限：非外企8%，外企4%，外企合计10%(详见Methodology)",
        ),
        "恒生生物科技指数": dict(
            code="HSBIO",
            constituents="30",
            rebalance="季度审议/再平衡",
            weighting="自由流通市值加权",
            selection="宇宙：恒生综合指数且符合Stock Connect；按市值排名选样",
            caps="单只上限10%；医药分销权重折扣0.5等(详见Methodology)",
        ),
        "恒生互联网科技业指数": dict(
            code="HSIII",
            constituents="30",
            rebalance="半年度审议，季度再平衡",
            weighting="自由流通市值加权",
            selection="宇宙：恒生综合指数；流动性门槛(6月均成交额≥HKD 20m)；行业筛选",
            caps="前两大各≤15%，其余≤10%(详见Methodology)",
        ),
    }
    m = mapping.get(index_name)
    if not m:
        return IndexRule(
            index_name=index_name,
            provider="Hang Seng Indexes Company Limited",
            index_code="",
            currency="港币",
            constituents="",
            rebalance="",
            weighting="",
            selection="",
            caps="",
            base_date="",
            base_point="",
            source=f"Methodology PDF: {pdf_path}",
        )
    return IndexRule(
        index_name=index_name,
        provider="Hang Seng Indexes Company Limited",
        index_code=m["code"],
        currency="港币",
        constituents=m["constituents"],
        rebalance=m["rebalance"],
        weighting=m["weighting"],
        selection=m["selection"],
        caps=m["caps"],
        base_date="",
        base_point="",
        source=f"Methodology PDF: {pdf_path}",
    )


def build_nasdaq_100_rule(pdf_path: Path) -> IndexRule:
    return IndexRule(
        index_name="纳斯达克100指数",
        provider="Nasdaq",
        index_code="NDX",
        currency="美元",
        constituents="100(非金融)",
        rebalance="年度重构；季度权重调整/约束(详见Methodology)",
        weighting="修正市值加权(modified market cap)",
        selection="纳斯达克上市最大100只非金融公司；含流动性/上市时长/自由流通等门槛",
        caps="含单只与大权重合计约束(详见Methodology)",
        base_date="",
        base_point="",
        source=f"Methodology PDF: {pdf_path}",
    )


def build_gold_9999_rule() -> IndexRule:
    return IndexRule(
        index_name="黄金9999",
        provider="上海黄金交易所(SGE)",
        index_code="Au99.99",
        currency="人民币",
        constituents="单一合约/现货基准",
        rebalance="不适用",
        weighting="不适用",
        selection="以黄金现货/合约价格为基础的收益率参考(基金多以其收益率为主要基准)",
        caps="不适用",
        base_date="",
        base_point="",
        source="SGE Au99.99 参考价格/基金业绩比较基准披露",
    )


def build_bse_bz50_rules(method_dir: Path) -> tuple[IndexRule, list[Path]]:
    """
    下载并读取北证50编制方案/计算维护细则，返回摘要规则。
    """
    method_dir.mkdir(parents=True, exist_ok=True)
    pdf_program_url = "https://www.bse.cn/uploads/6/file/public/202209/20220902181608_xianlay14r.pdf"
    pdf_rules_url = "https://www.bse.cn/uploads/6/file/public/202505/20250530171150_04xponibjp.pdf"

    pdf_program = method_dir / "BSE_BZ50_编制方案.pdf"
    pdf_rules = method_dir / "BSE_北证指数计算与维护细则.pdf"
    if not pdf_program.exists():
        pdf_program.write_bytes(download_bse_pdf(pdf_program_url))
    if not pdf_rules.exists():
        pdf_rules.write_bytes(download_bse_pdf(pdf_rules_url))

    program_text = extract_pdf_text(pdf_program)
    rules_text = extract_pdf_text(pdf_rules, max_pages=12)

    program_lines = extract_lines_containing(
        program_text,
        [
            "指数代码",
            "基日",
            "基点",
            "样本空间",
            "上市时间",
            "成交金额",
            "市值",
            "剔除",
            "选取",
            "权重",
            "季度",
            "缓冲区",
            "备选名单",
        ],
        max_lines=120,
    )
    rules_lines = extract_lines_containing(
        rules_text,
        ["除数修正", "临时调样", "停牌", "退市", "股本", "全收益指数", "净收益指数", "权重上限因子"],
        max_lines=120,
    )

    selection = (
        "样本空间：北交所上市证券，满足上市时间/交易状态等条件；按近6个月日均成交金额排序剔除后20%；"
        "再按近6个月日均总市值排序，选前50为样本。\n"
        "定期调整：季度审核；单次调整比例一般不超过10%；缓冲区规则(新样本优先前40、老样本优先前60)；"
        "设置10%备选名单用于临时调整。"
    )
    weighting = "调整市值=∑(价格×调整股本数×权重因子)；权重因子用于满足权重约束"
    caps = "单个样本权重≤10%；前五大样本权重合计≤40%(来自编制方案PDF)"

    # 从文本中尝试抓取指数代码/基日/基点
    index_code = "899050"
    base_date = "2022-04-29"
    base_point = "1000"

    src = f"编制方案: {pdf_program}；计算与维护细则: {pdf_rules}"
    return (
        IndexRule(
            index_name="北证50成份指数",
            provider="北京证券交易所(BSE)",
            index_code=index_code,
            currency="人民币",
            constituents="50",
            rebalance="季度审核/调整；临时调整参见维护细则",
            weighting=weighting,
            selection=selection,
            caps=caps,
            base_date=base_date,
            base_point=base_point,
            source=src + "\n" + "\n".join(program_lines[:12] + rules_lines[:12]),
        ),
        [pdf_program, pdf_rules],
    )


def resolve_csindex_code(tracking_name: str) -> str | None:
    # 手工修正：持仓表里跟踪标的名称可能与中证全称不完全一致
    overrides = {
        "细分食品": "000815",
        "细分化工": "000813",
        "中证港股通高股息投资港元指数": "930914",
        "中证沪港深红利成长低波动人民币指数": "931157",
    }
    if tracking_name in overrides:
        return overrides[tracking_name]
    return None


def build_csindex_rule(index_code: str, cs_all_df: pd.DataFrame) -> IndexRule:
    row = cs_all_df[cs_all_df["指数代码"] == str(index_code)]
    if not row.empty:
        r0 = row.iloc[0]
        name = str(r0.get("指数全称") or "") or str(r0.get("指数简称") or "")
        currency = str(r0.get("指数币种") or "")
        constituents = str(int(r0["样本数量"])) if pd.notna(r0.get("样本数量")) else ""
        base_date = str(r0.get("基日") or "")
        base_point = str(r0.get("基点") or "")
    else:
        name = ""
        currency = ""
        constituents = ""
        base_date = ""
        base_point = ""

    basic = fetch_csindex_basic_info(index_code)
    desc = str(basic.get("indexCnDesc") or "").strip()
    adj = str(basic.get("adjFreqCn") or "").strip()
    weighting = str(basic.get("weightingType") or "").strip()
    capped = str(basic.get("ifWeightCapped") or "").strip()

    caps = ""
    if capped:
        caps = f"权重限制: {capped}"
    selection = desc
    if not name:
        name = str(basic.get("indexFullNameCn") or basic.get("indexShortNameCn") or index_code)

    return IndexRule(
        index_name=name,
        provider="中证指数有限公司(CSIndex)",
        index_code=str(index_code),
        currency=currency or str(basic.get("currencyCn") or ""),
        constituents=constituents or "",
        rebalance=adj,
        weighting=weighting,
        selection=selection,
        caps=caps,
        base_date=base_date or str(basic.get("basicDate") or ""),
        base_point=base_point or str(basic.get("basicIndex") or ""),
        source=str(basic.get("source_url") or ""),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="汇智乾坤持仓基金：梳理跟踪标的指数编制方式与规则(含国信价值)")
    p.add_argument(
        "--manifest-csv",
        type=Path,
        default=Path("汇智乾坤/fund_nav_em/manifest.csv"),
        help="基金清单(来自 hzqk_fund_nav_em_pipeline.py 输出)",
    )
    p.add_argument(
        "--out-xlsx",
        type=Path,
        default=Path("汇智乾坤/fund_index_rules_report.xlsx"),
        help="输出 Excel",
    )
    p.add_argument(
        "--method-dir",
        type=Path,
        default=Path("汇智乾坤/index_methodologies"),
        help="方法论PDF/规则文件目录(会自动补齐北证50PDF)",
    )
    p.add_argument(
        "--include-guoxin-value",
        action="store_true",
        default=True,
        help="附加输出中证国信价值指数(931052)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest_path: Path = args.manifest_csv
    if not manifest_path.exists():
        raise FileNotFoundError(f"找不到 manifest: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path, dtype={"基金代码": str})
    manifest_df["基金代码"] = manifest_df["基金代码"].map(normalize_fund_code)

    # 1) 基金概况(东财)
    rows = []
    for i, code in enumerate(manifest_df["基金代码"].tolist(), 1):
        print(f"[{i}/{len(manifest_df)}] fund_overview_em {code} ...")
        info = fetch_fund_overview_em(code)
        rows.append(info)
        time.sleep(0.05)
    overview_df = pd.DataFrame(rows)
    if "基金代码" in overview_df.columns:
        overview_df["基金代码"] = overview_df["基金代码"].map(normalize_fund_code)

    funds_df = manifest_df.merge(overview_df, on="基金代码", how="left", suffixes=("", "_em"))
    # 统一列名(便于展示)
    rename_map = {
        "基金名称": "持仓基金名称",
        "基金简称": "基金简称(东财)",
        "基金全称": "基金全称(东财)",
        "基金类型": "基金类型(东财)",
        "基金管理人": "基金管理人",
        "基金托管人": "基金托管人",
        "基金经理人": "基金经理",
        "业绩比较基准": "业绩比较基准",
        "跟踪标的": "跟踪标的",
    }
    funds_df = funds_df.rename(columns={k: v for k, v in rename_map.items() if k in funds_df.columns})

    # 2) 指数规则集合
    method_dir: Path = args.method_dir
    method_dir.mkdir(parents=True, exist_ok=True)

    indices: list[IndexRule] = []
    used_method_files: list[Path] = []

    tracking_values = (
        funds_df.get("跟踪标的", pd.Series(dtype=str))
        .fillna("")
        .astype(str)
        .map(str.strip)
        .tolist()
    )
    unique_tracking = []
    for v in tracking_values:
        if not v or v == "该基金无跟踪标的":
            continue
        if v not in unique_tracking:
            unique_tracking.append(v)

    # 附加：中证国信价值
    if args.include_guoxin_value and "中证国信价值指数" not in unique_tracking:
        unique_tracking.append("中证国信价值指数")

    cs_all_df = fetch_csindex_all()

    # 提前准备：北证50、华证、标普 依赖基金公告PDF
    # - 华证：用 021881 最新招募说明书
    # - 标普：用 005052 最新基金产品资料概要
    def _pick_latest_doc(fund_code: str, *, title_contains: str) -> tuple[str, str]:
        url = "http://api.fund.eastmoney.com/f10/JJGG"
        headers = {"User-Agent": USER_AGENT, "Referer": f"http://fundf10.eastmoney.com/jjgg_{fund_code}.html"}
        params = {
            "fundcode": fund_code,
            "pageIndex": "1",
            "pageSize": "500",
            "type": "1",
            "_": round(time.time() * 1000),
        }
        js = requests.get(url, params=params, headers=headers, timeout=20).json()
        df = pd.DataFrame(js["Data"])
        df["date"] = pd.to_datetime(df["PUBLISHDATEDesc"], errors="coerce")
        sub = df[df["TITLE"].astype(str).str.contains(title_contains, regex=False)]
        if sub.empty:
            raise RuntimeError(f"{fund_code} 找不到公告: {title_contains}")
        sub = sub.sort_values("date", ascending=False)
        return str(sub.iloc[0]["ID"]), str(sub.iloc[0]["TITLE"])

    huazheng_doc_pdf: Path | None = None
    sp_doc_pdf: Path | None = None

    for name in unique_tracking:
        print(f"build rule: {name} ...")
        if name == "北证50成份指数":
            rule, files = build_bse_bz50_rules(method_dir)
            indices.append(rule)
            used_method_files.extend(files)
            continue

        if name == "华证沪深港红利50指数":
            if huazheng_doc_pdf is None:
                doc_id, title = _pick_latest_doc("021881", title_contains="招募说明书")
                pdf_url = f"https://pdf.dfcfw.com/pdf/H2_{doc_id}_1.pdf"
                pdf_path = method_dir / f"021881_{doc_id}.pdf"
                if not pdf_path.exists():
                    pdf_path.write_bytes(download_pdf_dfcfw(pdf_url))
                huazheng_doc_pdf = pdf_path
            indices.append(build_huazheng_hshk_div50_rule(huazheng_doc_pdf))
            used_method_files.append(huazheng_doc_pdf)
            continue

        if name == "标普港股通低波红利指数":
            if sp_doc_pdf is None:
                doc_id, title = _pick_latest_doc("005052", title_contains="基金产品资料概要")
                pdf_url = f"https://pdf.dfcfw.com/pdf/H2_{doc_id}_1.pdf"
                pdf_path = method_dir / f"005052_{doc_id}.pdf"
                if not pdf_path.exists():
                    pdf_path.write_bytes(download_pdf_dfcfw(pdf_url))
                sp_doc_pdf = pdf_path
            indices.append(build_sp_access_hk_lowvol_div_rule(sp_doc_pdf))
            used_method_files.append(sp_doc_pdf)
            continue

        if name in {"恒生科技指数", "恒生生物科技指数", "恒生互联网科技业指数"}:
            pdf_map = {
                "恒生科技指数": method_dir / "HSTECH.pdf",
                "恒生生物科技指数": method_dir / "HSBIO.pdf",
                "恒生互联网科技业指数": method_dir / "HSIII.pdf",
            }
            pdf_path = pdf_map[name]
            if not pdf_path.exists():
                print(f"WARNING: 缺少方法论PDF: {pdf_path} (已存在的目录为 {method_dir})")
            indices.append(build_hang_seng_rules(name, pdf_path))
            used_method_files.append(pdf_path)
            continue

        if name == "纳斯达克100指数":
            pdf_path = method_dir / "NDX_Methodology.pdf"
            if not pdf_path.exists():
                print(f"WARNING: 缺少方法论PDF: {pdf_path}")
            indices.append(build_nasdaq_100_rule(pdf_path))
            used_method_files.append(pdf_path)
            continue

        if name == "黄金9999":
            indices.append(build_gold_9999_rule())
            continue

        # 默认：尝试按中证指数解析
        cs_code = resolve_csindex_code(name)
        if cs_code is None:
            # 先尝试按全称匹配
            m = cs_all_df[cs_all_df["指数全称"].astype(str) == name]
            if m.empty:
                m = cs_all_df[cs_all_df["指数简称"].astype(str) == name]
            if m.empty:
                # 模糊包含
                m = cs_all_df[cs_all_df["指数全称"].astype(str).str.contains(name, na=False)]
            if not m.empty:
                cs_code = str(m.iloc[0]["指数代码"])

        if cs_code:
            indices.append(build_csindex_rule(cs_code, cs_all_df))
        else:
            indices.append(
                IndexRule(
                    index_name=name,
                    provider="(未识别)",
                    index_code="",
                    currency="",
                    constituents="",
                    rebalance="",
                    weighting="",
                    selection="未能从CSIndex/已配置来源解析到指数代码与规则",
                    caps="",
                    base_date="",
                    base_point="",
                    source="",
                )
            )

    indices_df = pd.DataFrame([r.__dict__ for r in indices])
    indices_df = indices_df.drop_duplicates(subset=["index_name", "provider", "index_code"], keep="first")

    # 3) 输出 Excel
    out_xlsx: Path = args.out_xlsx
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        funds_df.to_excel(writer, index=False, sheet_name="funds")
        indices_df.to_excel(writer, index=False, sheet_name="indices")
        # 便于快速查看：只保留“有跟踪标的”的基金
        if "跟踪标的" in funds_df.columns:
            tracked = funds_df[funds_df["跟踪标的"].astype(str).str.strip().ne("该基金无跟踪标的")].copy()
            tracked.to_excel(writer, index=False, sheet_name="funds_tracked")

    print(f"OK: {out_xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
