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
import socket
import subprocess
import sys
import threading
import time
import webbrowser

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def _stop_stale_dashboard_on_port(port: int) -> bool:
    """若同端口已被旧版 30_run_dashboard.py 占用，仅安全结束该旧进程，避免前端连到过期后端。"""
    if os.name != "nt":
        return False
    my_pid = os.getpid()
    ps_cmd = (
        f"$pids = (Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction SilentlyContinue).OwningProcess | Select-Object -Unique; "
        f"foreach ($id in $pids) {{ "
        f"  if ($id -and $id -ne {my_pid}) {{ "
        f"    $p = Get-CimInstance Win32_Process -Filter \"ProcessId = $id\" -ErrorAction SilentlyContinue; "
        f"    if ($p -and $p.CommandLine -like '*30_run_dashboard.py*') {{ "
        f"      Stop-Process -Id $id -Force -ErrorAction SilentlyContinue; Write-Output $id "
        f"    }} "
        f"  }} "
        f"}}"
    )
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True, text=True, timeout=5,
        )
        stopped = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip().isdigit()]
        if stopped:
            time.sleep(0.5)
            return True
    except Exception:
        pass
    return False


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

    if _is_port_in_use(args.host, args.port):
        if _stop_stale_dashboard_on_port(args.port):
            print(f"  [自动更新] 已关闭端口 {args.port} 上的旧版量化主控进程，正在启动最新版本...", flush=True)
        else:
            print(f"  [错误] 端口 {args.port} 已被其他程序占用，请换用 --port 参数或关闭占用程序。", flush=True)
            sys.exit(1)

    url = f"http://{args.host}:{args.port}"
    print(f"=== Glacier 量化主控终端已启动：{url} ===", flush=True)
    print("  冰川恒静，默有千钧 | 2槽×25% 稳健半仓 / 交易日 09:25:05 竞价选股 & 18:30:00 盘后闭环", flush=True)
    print("  关闭本窗口即可停止服务与后台调度器。", flush=True)

    if not args.no_browser:
        threading.Thread(target=_open_app_window, args=(url,), daemon=True).start()

    uvicorn.run("src.dashboard.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
