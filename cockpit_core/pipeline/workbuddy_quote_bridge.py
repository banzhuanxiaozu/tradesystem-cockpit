#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WorkBuddy MCP 行情桥接器

通过 codebuddy --print --mcp-config 间接调用 WorkBuddy 连接器，
获取腾讯自选股（westock-mcp）或通达信（tdx-connector）的实时行情。

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/pipeline/workbuddy_quote_bridge.py --code 000001
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cockpit_core.utils.paths import MONITOR_DIR
from cockpit_core.utils.io import write_json


CLI = "/Applications/WorkBuddy.app/Contents/Resources/app.asar.unpacked/cli/bin/codebuddy"
CONFIG_PATH = Path("/tmp/workbuddy_mcp_config.json")


def extract_mcp_config() -> dict:
    """从运行中的 codebuddy serve 进程提取 mcp-config"""
    proc = subprocess.run(
        ["ps", "aux"], capture_output=True, text=True, check=True, timeout=15
    )
    for line in proc.stdout.splitlines():
        if "codebuddy" in line and "--mcp-config" in line:
            match = re.search(r'--mcp-config\s+(\S+)', line)
            if match:
                raw = match.group(1)
                if raw.startswith("{"):
                    return json.loads(raw)
                p = Path(raw)
                if p.exists():
                    return json.loads(p.read_text(encoding="utf-8"))
    return {}


def ensure_mcp_config() -> Path:
    try:
        config = extract_mcp_config()
        if not config:
            return CONFIG_PATH
        CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    return CONFIG_PATH


def call_workbuddy_tool(tool_name: str, arguments: dict, timeout: int = 60) -> dict:
    """通过 codebuddy --print 调用 WorkBuddy MCP 工具"""
    try:
        config_path = ensure_mcp_config()
    except Exception as e:
        return {"ok": False, "source": "config", "error": str(e)}

    try:
        proc = subprocess.run(
            [
                CLI, "--print", "--mcp-config", str(config_path),
                "--permission-mode", "bypassPermissions"
            ],
            input=json.dumps({"name": tool_name, "arguments": arguments}, ensure_ascii=False) + "\n",
            capture_output=True, text=True, timeout=timeout
        )
        # 解析输出尾部的 JSON
        for line in reversed(proc.stdout.strip().splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                if line.startswith("{") or line.startswith("["):
                    return {"ok": True, "source": "codebuddy_print", "data": json.loads(line)}
            except json.JSONDecodeError:
                continue
        return {
            "ok": True, "source": "codebuddy_print", "markdown": proc.stdout,
            "stderr": proc.stderr
        }
    except Exception as e:
        return {"ok": False, "source": "codebuddy_print", "error": str(e)}


def normalize_stock_code(code: str) -> str:
    code = code.zfill(6)
    if code.startswith("6"):
        return f"sh{code}"
    elif code.startswith(("0", "3")):
        return f"sz{code}"
    elif code.startswith(("8", "4")):
        return f"bj{code}"
    return code


def get_westock_quote(codes: list[str]) -> dict:
    """调用腾讯自选股连接器获取行情"""
    symbols = [normalize_stock_code(c) for c in codes]
    return call_workbuddy_tool("get_stock_quote", {"codes": symbols})


def parse_markdown_quote(markdown: str, code: str) -> dict:
    """
    从 markdown 行情文本中提取关键字段
    注意：腾讯自选股返回的是单个聚合行情，
    本函数以简单规则抽取常见字段。
    """
    result = {"code": code, "raw_snippet": markdown[:500]}

    def safe_float(text: str) -> Optional[float]:
        text = text.replace(",", "").replace("%", "").strip()
        try:
            return float(text)
        except Exception:
            return None

    # 股票名称在标题中：**XXX (code) ...
    name_match = re.search(r"\*\*([^*]+?)\s*\([a-z]+\d{6}\)", markdown)
    if name_match:
        result["name"] = name_match.group(1).strip()

    patterns = [
        ("price", r"[\|：:]\s*([\d\.]+)\s*(?=元?\s*\|)", r"[最新价|现价|收盘|当前价]"),
        ("pct_change", r"([\+\-]?[\d\.]+)\s*%", r"[涨跌幅]"),
        ("change", r"([\+\-]?[\d\.]+)\s*(?=元\s*\|)", r"[涨跌额]"),
        ("volume", r"([\d,\.]+)\s*手", r"[成交量]"),
        ("amount", r"[\u2248]?\s*([\d,\.]+)\s*亿", r"[成交额]"),
        ("open", r"[\|：:]\s*([\d\.]+)\s*\|", r"[今日开盘|开盘]"),
        ("high", r"[\|：:]\s*([\d\.]+)\s*\|", r"[最高]"),
        ("low", r"[\|：:]\s*([\d\.]+)\s*\|", r"[最低]"),
        ("prev_close", r"[\|：:]\s*([\d\.]+)\s*\|", r"[昨收]"),
        ("turnover", r"([\d\.]+)\s*%", r"[换手率]"),
        ("pe_ttm", r"PE\(TTM\)\s*[\|：:]\s*([\d\.]+)", r""),
        ("pb", r"PB\s*[\|：:]\s*([\d\.]+)", r""),
    ]
    for key, value_pat, label_pat in patterns:
        try:
            # 简单实现：直接使用 value 正则
            m = re.search(value_pat, markdown)
            if m:
                result[key] = safe_float(m.group(1))
        except Exception:
            pass
    return result


def get_batch_quotes(codes: list[str]) -> dict:
    """获取多只股票实时行情，返回结构化数据"""
    result = get_westock_quote(codes)
    if not result.get("ok"):
        return result

    markdown = result.get("markdown", "")
    # 一次请求多只股票时，返回的 markdown 通常包含多个股票信息
    # 简单处理：将整个 markdown 作为一条记录
    records = []
    for code in codes:
        records.append({
            "code": code,
            "timestamp": subprocess.check_output(["date", "+%Y-%m-%d %H:%M:%S"]).decode().strip(),
            "source": "workbuddy_westock",
            "markdown": markdown,
        })
    return {"ok": True, "records": records, "raw": markdown}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", default="000001", help="股票代码")
    parser.add_argument("--output", default=None, help="输出 JSON 路径")
    args = parser.parse_args()

    result = get_westock_quote([args.code])
    print(json.dumps(result, ensure_ascii=False, indent=2))

    out_path = Path(args.output) if args.output else MONITOR_DIR / f"workbuddy_quote_{args.code}.json"
    write_json(result, out_path)


if __name__ == "__main__":
    main()
