#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WorkBuddy MCP HTTP 客户端

直接连接 WorkBuddy 的 connector-proxy (http://127.0.0.1:62573/mcp)，
调用 westock-mcp / tdx-connector 等连接器的工具，获取实时行情和 K 线数据。

使用：
    cd ~/Desktop/TradeSystem_macOS20260119
    .venv/bin/python cockpit_core/pipeline/workbuddy_mcp_client.py --code 000001
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import requests


DEFAULT_MCP_URL = "http://127.0.0.1:62573/mcp"


def _extract_mcp_config_from_process() -> dict:
    """从运行中的 codebuddy serve 进程提取 Authorization 和 Session ID"""
    proc = subprocess.run(
        ["ps", "aux"], capture_output=True, text=True, check=True, timeout=15
    )
    for line in proc.stdout.splitlines():
        if "codebuddy" in line and "--mcp-config" in line:
            auth_match = re.search(r'"Authorization":"Bearer ([^"]+)"', line)
            session_match = re.search(r'"X-WorkBuddy-Session-Id":"([^"]+)"', line)
            if auth_match and session_match:
                return {
                    "url": DEFAULT_MCP_URL,
                    "authorization": auth_match.group(1),
                    "session_id": session_match.group(1),
                }
    return {}


class WorkBuddyMCPClient:
    def __init__(self, url: str = None, authorization: str = None, session_id: str = None):
        self.url = url or DEFAULT_MCP_URL
        self.authorization = authorization
        self.session_id = session_id
        self._session: Optional[requests.Session] = None
        self._mcp_session_id: Optional[str] = None

    def _ensure_session(self) -> requests.Session:
        if self._session is None:
            self._session = requests.Session()
            if not self.authorization or not self.session_id:
                config = _extract_mcp_config_from_process()
                self.authorization = self.authorization or config.get("authorization")
                self.session_id = self.session_id or config.get("session_id")
        return self._session

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.authorization}",
            "X-WorkBuddy-Session-Id": self.session_id,
            "mcp-session-id": self._mcp_session_id or "",
        }

    def _initialize(self) -> bool:
        session = self._ensure_session()
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "cockpit", "version": "1.0"},
            },
        }
        r = session.post(self.url, headers=self._headers(), json=payload, timeout=10)
        r.raise_for_status()
        mcp_session_id = r.headers.get("mcp-session-id")
        if mcp_session_id:
            self._mcp_session_id = mcp_session_id
            return True
        return False

    def _parse_sse_response(self, r: requests.Response) -> Any:
        raw = bytearray()
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                raw.extend(chunk)
        text = raw.decode("utf-8", errors="replace")
        data_lines = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
        if not data_lines:
            return None
        return json.loads("".join(data_lines))

    def call(self, tool_name: str, arguments: dict, timeout: int = 60) -> dict:
        """调用 WorkBuddy MCP 工具"""
        try:
            if not self._mcp_session_id:
                if not self._initialize():
                    return {"ok": False, "error": "initialize failed"}

            session = self._ensure_session()
            payload = {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
            r = session.post(self.url, headers=self._headers(), json=payload, timeout=timeout, stream=True)
            r.raise_for_status()
            data = self._parse_sse_response(r)
            if data is None:
                return {"ok": False, "error": "empty response"}
            if "error" in data:
                return {"ok": False, "error": data["error"]}
            return {"ok": True, "data": data.get("result", {})}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def normalize_code(self, code: str) -> str:
        code = code.zfill(6)
        if code.startswith("6"):
            return f"sh{code}"
        elif code.startswith(("0", "3")):
            return f"sz{code}"
        elif code.startswith(("8", "4")):
            return f"bj{code}"
        return code

    def get_quote(self, codes: list[str]) -> dict:
        """获取实时行情"""
        symbols = ",".join([self.normalize_code(c) for c in codes])
        return self.call("westock-mcp_data_quote", {"codes": symbols})

    def get_kline(self, codes: list[str], period: str = "day", limit: int = 100, start: str = None, end: str = None) -> dict:
        """获取 K 线数据"""
        symbols = ",".join([self.normalize_code(c) for c in codes])
        args = {"codes": symbols, "period": period, "limit": limit}
        if start:
            args["start"] = start
        if end:
            args["end"] = end
        return self.call("westock-mcp_data_kline", args)

    def get_minute(self, code: str, days: int = 1) -> dict:
        """获取分钟行情"""
        return self.call("westock-mcp_data_minute", {"code": self.normalize_code(code), "days": days})

    def get_market_overview(self, type_: str = "summary") -> dict:
        """获取市场概览"""
        return self.call("westock-mcp_data_market_overview", {"type": type_})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", default="000001", help="股票代码")
    parser.add_argument("--tool", default="quote", choices=["quote", "kline", "minute", "overview"])
    args = parser.parse_args()

    client = WorkBuddyMCPClient()
    if args.tool == "quote":
        result = client.get_quote([args.code])
    elif args.tool == "kline":
        result = client.get_kline([args.code], limit=60)
    elif args.tool == "minute":
        result = client.get_minute(args.code)
    else:
        result = client.get_market_overview()

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
