r"""Step 30: 启动 Glacier 量化主控终端本地服务（冰川恒静，默有千钧 / FastAPI + 交易日 09:25:05 & 18:30 自动调度）。

用法：
    .\.venv\Scripts\python.exe scripts\30_run_dashboard.py                  # 启动并自动以独立应用窗口打开
    .\.venv\Scripts\python.exe scripts\30_run_dashboard.py --no-browser     # 仅启动后台服务
    .\.venv\Scripts\python.exe scripts\30_run_dashboard.py --port 8765      # 指定端口
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _open_app_window(url: str) -> None:
    """优先使用 Edge / Chrome 的 --app 独立窗口模式打开，保持桌面终端级观感。"""
    time.sleep(1.3)
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
            try:
                subprocess.Popen([exe, f"--app={url}", "--window-size=1320,880"])
                return
            except OSError:
                continue
    webbrowser.open(url)


def main() -> None:
    ap = argparse.ArgumentParser(description="启动 Glacier 量化主控终端（冰川恒静，默有千钧）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="仅启动服务，不自动弹窗口")
    args = ap.parse_args()

    import uvicorn

    url = f"http://{args.host}:{args.port}"
    print(f"=== Glacier 量化主控终端已启动：{url} ===", flush=True)
    print("  冰川恒静，默有千钧 | 2槽×25% 稳健半仓 / 交易日 09:25:05 竞价选股 & 18:30:00 盘后闭环", flush=True)
    print("  关闭本窗口即可停止服务与后台调度器。", flush=True)

    if not args.no_browser:
        threading.Thread(target=_open_app_window, args=(url,), daemon=True).start()

    uvicorn.run("src.dashboard.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
