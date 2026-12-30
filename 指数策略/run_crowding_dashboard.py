#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
拥挤度可视化看板启动脚本
默认启动旧版（Flask 静态 HTML）并在服务就绪后打开浏览器；
如需新版 React/Vite 前端，可使用 `--mode vite`。
"""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def is_port_open(port: int, host: str = "127.0.0.1", timeout: float = 1.0) -> bool:
    """简单检测端口是否已被监听"""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def http_get(url: str, timeout: float = 1.0) -> Optional[int]:
    """返回状态码，异常时返回 None，禁用代理以避免本地回环被代理干扰"""
    req = urllib.request.Request(url, headers={"User-Agent": "crowding-dashboard/healthcheck"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:  # noqa: S310
            return resp.getcode()
    except urllib.error.HTTPError as exc:
        return exc.code
    except Exception:
        return None


def wait_for_http(
    url: str,
    retries: int = 30,
    interval: float = 0.5,
    name: str = "",
    proc: Optional[subprocess.Popen] = None,
    log_path: Optional[Path] = None,
) -> bool:
    """
    等待 HTTP 200/204/302 就绪；若关联的子进程提前退出则立即返回失败。
    """
    for _ in range(retries):
        if proc is not None and proc.poll() is not None:
            print(f"[ERROR] {name or '服务'}进程已退出，退出码 {proc.returncode}")
            if log_path:
                print(f"       请查看日志: {log_path}")
            return False
        status = http_get(url, timeout=1.0)
        if status and 200 <= status < 400:
            if name:
                print(f"[OK] {name} 已就绪: {url}")
            return True
        time.sleep(interval)
    if name:
        print(f"[WARN] {name} 未在预期时间内响应: {url}")
    return False


def check_python_dependencies() -> bool:
    """检查必需的 Python 依赖包"""
    required_packages = ["fastapi", "uvicorn", "pandas", "flask", "flask_cors"]
    missing = []
    for pkg in required_packages:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print("[ERROR] 缺少 Python 依赖包: " + ", ".join(missing))
        print("        请先执行: python -m pip install " + " ".join(missing))
        return False
    return True


def check_node_tools(frontend_dir: Path) -> bool:
    """检查 Node / npm 是否可用"""
    node = shutil.which("node")
    npm = shutil.which("npm")
    if not node or not npm:
        print("[ERROR] 未检测到 node/npm，请先安装 Node.js (>=18)。")
        return False

    pkg_json = frontend_dir / "package.json"
    node_modules = frontend_dir / "node_modules"
    if pkg_json.exists() and not node_modules.exists():
        print("[WARN] 未发现 node_modules，建议先执行一次 npm install")
    return True


def ensure_node_bin_permissions(frontend_dir: Path) -> int:
    """
    修复 node_modules/.bin 及关键可执行脚本的执行权限，返回修复的文件数量。
    """
    bin_dir = frontend_dir / "node_modules" / ".bin"
    fixed = 0

    def _fix_one(path: Path) -> None:
        nonlocal fixed
        if not path.exists():
            return
        try:
            mode = path.stat().st_mode
            if mode & 0o111:
                return
            path.chmod(mode | 0o111)
            fixed += 1
        except Exception as exc:  # pragma: no cover - 仅日志提示
            print(f"[WARN] 修复前端可执行权限失败 {path}: {exc}")

    if bin_dir.exists():
        for item in bin_dir.iterdir():
            if item.is_file():
                _fix_one(item)

    # 单独处理 vite 的入口脚本
    _fix_one(frontend_dir / "node_modules" / "vite" / "bin" / "vite.js")

    if fixed:
        print(f"[INFO] 已修复 {fixed} 个前端可执行文件权限")
    return fixed


# ---------------------------------------------------------------------------
# 启动后端
# ---------------------------------------------------------------------------
def start_backend_if_needed(api_port: int, project_root: Path) -> tuple[Optional[subprocess.Popen], bool]:
    """
    若后端未运行，自动启动 FastAPI (uvicorn)，并等待健康检查通过。
    返回启动的进程句柄；若已在运行则返回 None。
    """
    health_url = f"http://127.0.0.1:{api_port}/health"

    if is_port_open(api_port) and wait_for_http(health_url, retries=5, interval=0.5, name="后端健康检查"):
        print(f"[INFO] 后端已在端口 {api_port} 运行，无需重复启动")
        return None, True

    print(f"[INFO] 尝试启动后端服务 (FastAPI) ...")
    log_path = project_root / "uvicorn_backend.log"
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.app.main:app",
        "--host",
        "0.0.0.0",
        "--port",
        str(api_port),
    ]
    try:
        log_file = open(log_path, "a", encoding="utf-8")
    except Exception:
        log_file = subprocess.DEVNULL

    proc = subprocess.Popen(
        cmd,
        cwd=project_root,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        close_fds=True,
    )

    ready = wait_for_http(health_url, retries=30, interval=0.5, name="后端", proc=proc, log_path=log_path)
    if ready:
        print(f"[OK] 后端已启动: http://localhost:{api_port}")
    else:
        print(f"[WARN] 未能确认后端启动，请检查日志: {log_path}")
    return proc, ready


# ---------------------------------------------------------------------------
# 启动前端 (Vite)
# ---------------------------------------------------------------------------
def start_frontend(frontend_port: int, api_port: int, frontend_dir: Path) -> tuple[Optional[subprocess.Popen], bool]:
    """
    启动 Vite 开发服务器，设置 API 基址，等待前端可用。
    """
    env = os.environ.copy()
    env.setdefault("VITE_API_BASE", f"http://localhost:{api_port}")
    env.setdefault("VITE_PORT", str(frontend_port))

    ensure_node_bin_permissions(frontend_dir)

    log_path = frontend_dir / "vite.log"
    cmd = [
        "npm",
        "run",
        "dev",
        "--",
        "--host",
        "0.0.0.0",
        "--port",
        str(frontend_port),
    ]
    try:
        log_file = open(log_path, "a", encoding="utf-8")
    except Exception:
        log_file = subprocess.DEVNULL

    print(f"[INFO] 启动前端 (Vite) ...")
    proc = subprocess.Popen(
        cmd,
        cwd=frontend_dir,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        close_fds=True,
    )

    ready = wait_for_http(
        f"http://127.0.0.1:{frontend_port}",
        retries=60,
        interval=0.5,
        name="前端",
        proc=proc,
        log_path=log_path,
    )
    if not ready:
        if proc.poll() is not None:
            print(f"[ERROR] 前端进程已退出，退出码 {proc.returncode}，请查看日志: {log_path}")
        else:
            print(f"[WARN] 前端未在预期时间内响应，请检查日志: {log_path}")
    return proc, ready


# ---------------------------------------------------------------------------
# 启动旧版前端 (Flask 静态 HTML)
# ---------------------------------------------------------------------------
def run_legacy_flask_server(port: int) -> None:
    """启动 Flask 服务器（提供旧版静态 HTML 页面）"""
    from crowding_server import app  # pylint: disable=import-outside-toplevel

    app.run(host="0.0.0.0", port=port, debug=False)


# ---------------------------------------------------------------------------
# 浏览器
# ---------------------------------------------------------------------------
def open_browser(target_url: str, delay: float = 1.5) -> None:
    """延迟打开浏览器"""
    time.sleep(delay)
    print(f"[INFO] 打开浏览器: {target_url}")
    webbrowser.open(target_url)


def terminate_process(proc: Optional[subprocess.Popen], name: str) -> None:
    """安全终止子进程"""
    if proc is None:
        return
    if proc.poll() is not None:
        return
    print(f"[INFO] 停止{name}进程 ...")
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 60)
    print("拥挤度可视化看板启动程序")
    print("=" * 60)

    parser = argparse.ArgumentParser(description="启动拥挤度可视化看板")
    parser.add_argument(
        "--mode",
        choices=["legacy", "vite"],
        default=os.environ.get("CROWDING_DASHBOARD_MODE", "legacy"),
        help="启动模式：legacy(旧版HTML/Flask) 或 vite(React/Vite)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="旧版(Flask)端口，默认 5001，可通过环境变量 LEGACY_PORT/PORT 覆盖",
    )
    parser.add_argument(
        "--frontend-port",
        type=int,
        default=None,
        help="新版(Vite)端口，默认 5173，可通过环境变量 FRONTEND_PORT/PORT 覆盖",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=None,
        help="后端 API 端口，默认 8000，可通过环境变量 API_PORT 覆盖",
    )
    args = parser.parse_args()
    mode = args.mode
    api_port = args.api_port if args.api_port is not None else int(os.environ.get("API_PORT", 8000))

    if mode == "legacy":
        port = args.port if args.port is not None else int(os.environ.get("LEGACY_PORT", os.environ.get("PORT", 5001)))
        frontend_port = None
    else:
        frontend_port = (
            args.frontend_port
            if args.frontend_port is not None
            else int(os.environ.get("FRONTEND_PORT", os.environ.get("PORT", 5173)))
        )
        port = None

    # 路径
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    frontend_dir = project_root / "frontend"
    data_dir = script_dir / "processed_data"

    # 依赖检查
    print("\n[INFO] 检查 Python 依赖...")
    if not check_python_dependencies():
        return

    if mode == "vite":
        print("[INFO] 检查 Node / npm ...")
        if not check_node_tools(frontend_dir):
            return

    # 数据目录检查（旧版页面依赖该目录；新版前端也会读取同一套数据/接口）
    if not data_dir.exists():
        if mode == "legacy":
            print(f"[ERROR] 未找到指数数据目录: {data_dir}")
            sys.exit(1)
        print(f"[WARN] 未找到指数数据目录: {data_dir}")
    else:
        indicator_files = list(data_dir.glob("*_indicators.csv"))
        print(f"[INFO] 找到 {len(indicator_files)} 个指数数据文件")

    # 启动后端（仅对 vite 模式需要，legacy 模式的 Flask 服务器自带 API）
    backend_proc: Optional[subprocess.Popen] = None
    if mode == "vite":
        backend_proc, backend_ok = start_backend_if_needed(api_port, project_root)
        if not backend_ok:
            terminate_process(backend_proc, "后端")
            sys.exit(1)

    frontend_proc: Optional[subprocess.Popen] = None

    try:
        if mode == "legacy":
            assert port is not None
            target_url = f"http://localhost:{port}/dashboard"
            browser_thread = threading.Thread(target=open_browser, args=(target_url,), daemon=True)
            browser_thread.start()

            print("\n[INFO] 旧版(Flask)地址: " + f"http://localhost:{port}/dashboard")
            print("[INFO] 后端日志: project_root/uvicorn_backend.log")
            print("[INFO] 按 Ctrl+C 退出（仅关闭本次启动的后端进程，不影响已存在实例）")
            run_legacy_flask_server(port)
        else:
            assert frontend_port is not None
            frontend_proc, frontend_ok = start_frontend(frontend_port, api_port, frontend_dir)
            if not frontend_ok:
                terminate_process(frontend_proc, "前端")
                terminate_process(backend_proc, "后端")
                sys.exit(1)

            target_url = f"http://localhost:{frontend_port}/"
            browser_thread = threading.Thread(target=open_browser, args=(target_url,), daemon=True)
            browser_thread.start()

            print("\n[INFO] 后端日志: project_root/uvicorn_backend.log")
            print("[INFO] 前端日志: frontend/vite.log")
            print("[INFO] 按 Ctrl+C 退出（仅关闭本次启动的进程，不影响已存在实例）")

            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        print("\n[INFO] 接收到退出指令，正在清理进程...")
    finally:
        terminate_process(frontend_proc, "前端")
        terminate_process(backend_proc, "后端")
        print("[INFO] 进程已清理完毕，退出。")


if __name__ == "__main__":
    main()
