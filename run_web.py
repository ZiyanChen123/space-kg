#!/usr/bin/env python
"""
run_web.py — 平台 Web 服务启动入口

覆盖当前框架的全部功能，可通过网络远程访问。

用法
----
    # 仅本机访问（默认）
    python run_web.py

    # 允许局域网 / 远程访问
    python run_web.py --host 0.0.0.0 --port 8000

    # 指定默认知识图谱
    python run_web.py --kg data/final/kg_global_Q8.db

安全提示
--------
``--host 0.0.0.0`` 会把服务暴露到网络上。本服务**没有用户认证**，
如需公网访问请置于反向代理之后（Nginx + Basic Auth / HTTPS），
或仅在受信任的局域网内使用。
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))


def local_ips() -> List[str]:
    """列出本机的非回环 IPv4 地址（用于提示远程访问 URL）。"""
    ips: List[str] = []

    try:
        hostname = socket.gethostname()
        # 只取 IPv4，返回的 addr 一定是 str（AF_INET 的第一个字段是地址）
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            addr = info[4][0]
            if not isinstance(addr, str):
                continue
            if not addr.startswith("127.") and addr not in ips:
                ips.append(addr)
    except Exception:
        pass

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            addr = s.getsockname()[0]
            if isinstance(addr, str) and not addr.startswith("127.") and addr not in ips:
                ips.append(addr)
        finally:
            s.close()
    except Exception:
        pass

    return ips


def main() -> int:
    # 必须放在**第一句 print 之前**。后台启动时 stdout 被重定向到 ~/web.log，Python 对
    # 重定向的 stdout 默认用块缓冲（攒够 8KB 才落盘），日志会长时间是 0 字节。
    # enable_utf8_console() 会把它改成"每行立即刷新"（顺带解决 Windows GBK 编码）。
    try:
        from agent.logging_utils import enable_utf8_console

        enable_utf8_console()
    except Exception:
        pass

    parser = argparse.ArgumentParser(
        description="空间生物学知识超图平台 — Web 服务",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="监听地址；0.0.0.0 允许远程访问（默认 127.0.0.1）"
    )
    parser.add_argument("--port", "-p", type=int, default=8000, help="端口（默认 8000）")
    parser.add_argument("--kg", default="", help="启动时预加载的知识图谱文件路径（可选）")
    parser.add_argument("--reload", action="store_true", help="开发模式：代码变更自动重载")
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
    )
    parser.add_argument("--no-preload", action="store_true", help="不预加载知识图谱")
    args = parser.parse_args()

    import importlib.util

    missing = [m for m in ("fastapi", "uvicorn") if importlib.util.find_spec(m) is None]
    if missing:
        print(f"[ERR] 缺少依赖: {', '.join(missing)}")
        print("请先安装: pip install fastapi uvicorn")
        return 1

    static_index = ROOT_DIR / "web" / "static" / "index.html"
    if not static_index.exists():
        print(f"[ERR] 找不到前端文件: {static_index}")
        return 1

    print("=" * 68)
    print("  空间生物学知识超图平台")
    print("=" * 68)
    print(f"  本机访问 : http://127.0.0.1:{args.port}")
    if args.host == "0.0.0.0":
        for ip in local_ips():
            print(f"  远程访问 : http://{ip}:{args.port}")
        print("  提示     : 服务未启用认证，请仅在受信任网络中使用")
    else:
        print(f"  监听地址 : {args.host}（仅本机，如需远程请加 --host 0.0.0.0）")
    print("=" * 68)

    if not args.no_preload:
        try:
            from web.kg_service import get_kg_service

            service = get_kg_service()
            if args.kg:
                target = Path(args.kg)
                name = target.stem if target.suffix else str(target)
            else:
                name = service.default_name() or ""
            if name:
                loaded = service.load(name)
                print(
                    f"  已预加载 : {loaded.name}"
                    f"（实体 {loaded.n_entities}，二元关系 {loaded.n_binary}，"
                    f"超边 {loaded.n_hyperedges}）"
                )
            else:
                print("  [WARN] data/final/ 下没有找到知识图谱文件")
        except Exception as exc:
            print(f"  [WARN] 预加载失败（不影响启动）: {exc}")

    print("\n按 Ctrl+C 停止服务\n")

    import uvicorn

    from web.server import app

    # --reload 必须传"导入字符串"而不是 app 对象：uvicorn 的 run() 在 reload=True
    # （或 workers>1）却拿到非字符串时只 warning 一句就 sys.exit(1)。改成字符串后
    # 子进程要能重新 import，因此把工程根补进 PYTHONPATH。
    target: object = app
    if args.reload:
        existing = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT_DIR), *existing])
        target = "web.server:app"

    try:
        uvicorn.run(
            target,
            host=args.host,
            port=args.port,
            log_level=args.log_level,
            reload=args.reload,
            reload_dirs=[str(ROOT_DIR / "web"), str(ROOT_DIR / "agent")] if args.reload else None,
        )
    except KeyboardInterrupt:
        print("\n服务已停止")
    return 0


if __name__ == "__main__":
    sys.exit(main())
