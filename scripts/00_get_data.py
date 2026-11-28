"""00: 数据获取。clone 下来之后第一件事。

为什么需要这个脚本
    仓库里只有代码，`data/` 不进 Git（657 MB 的 raw 层，单文件就超 GitHub 100 MB 上限）。
    协作者要么下成品数据集，要么自己重跑管线。这个脚本负责把「要么」讲清楚，
    能下就直接下，不能下就打出确切的下一步命令 —— 而不是丢一句 FileNotFoundError。

两种模式
    --download   从 GitHub Releases 拉 data_v1.zip（建模够用，约 22 MB）
    --pipeline   打印重跑数据管线的命令（改特征的人需要）

用法
    ./.venv/Scripts/python.exe scripts/00_get_data.py            # 体检，告诉你缺什么
    ./.venv/Scripts/python.exe scripts/00_get_data.py --download  # 下载成品数据集
"""
from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

# 发布时打的 tag 和文件名，两者要对应上
RELEASE_TAG = "data-v1"
ASSET = "data_v1.zip"
URL = ("https://github.com/KeKejsy/Dragon-Tiger-List-Limit-Up-Prediction-Quant-Tool"
       f"/releases/download/{RELEASE_TAG}/{ASSET}")

# 建模必需（缺这些脚本 16/18 跑不了）
NEEDED = ["dataset_v1.parquet", "seal_features.parquet", "ds1440.parquet"]

PIPELINE = """\
重跑数据管线（改特征的人必须走这条，成品数据集里没有 raw 层）：

  ./.venv/Scripts/python.exe scripts/01_fetch_lhb.py         # 龙虎榜，约 2.5 分钟
  ./.venv/Scripts/python.exe scripts/04b_fetch_daily_sina.py # 日线，新浪源（东财会限流）
  ./.venv/Scripts/python.exe scripts/02_fetch_minute.py      # 5 分钟线，6 小时+，支持断点续传
  ./.venv/Scripts/python.exe scripts/03_build_features.py
  ./.venv/Scripts/python.exe scripts/05_build_dataset.py
  ./.venv/Scripts/python.exe scripts/10_build_seal_features.py

注意：
  · 东财 stock_zh_a_hist_em 约 700 只后触发限流，冷却 40 分钟以上，重试会延长冷却
  · 5 分钟线只有 baostock 有，2020 年起，跑一整晚是正常的
  · 建议挂 scripts/09_nightly.py 后台跑，它幂等且带锁"""


def status() -> tuple[list[str], list[str]]:
    have, miss = [], []
    for f in NEEDED:
        (have if (PROC / f).exists() else miss).append(f)
    return have, miss


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def download() -> int:
    PROC.mkdir(parents=True, exist_ok=True)
    print(f"下载 {URL}")
    try:
        with urllib.request.urlopen(URL, timeout=120) as r:
            total = int(r.headers.get("Content-Length") or 0)
            buf = io.BytesIO()
            got = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                buf.write(chunk)
                got += len(chunk)
                if total:
                    print(f"\r  {human(got)} / {human(total)} "
                          f"({got/total*100:.0f}%)", end="", flush=True)
            print()
        buf.seek(0)
        with zipfile.ZipFile(buf) as z:
            names = z.namelist()
            print(f"压缩包内 {len(names)} 个文件，解压到 {PROC}")
            z.extractall(PROC)
        return 0
    except Exception as e:
        print(f"\n[失败] {type(e).__name__}: {e}")
        print("可能原因：Release 还没建、tag 名不是 data-v1、或者网络不通。")
        print(f"手动下载：打开仓库 Releases 页面，拿 {ASSET}，解压到 data/processed/")
        return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="从 Releases 下载成品数据集")
    ap.add_argument("--pipeline", action="store_true", help="打印重跑管线的命令")
    args = ap.parse_args()

    print("=== 数据体检 ===")
    print(f"项目根目录 {ROOT}")
    have, miss = status()
    for f in NEEDED:
        p = PROC / f
        mark = "OK  " if p.exists() else "缺失"
        size = f"  {human(p.stat().st_size)}" if p.exists() else ""
        print(f"  [{mark}] data/processed/{f}{size}")

    raw_lhb = RAW / "lhb"
    n_raw = len(list(raw_lhb.glob("*.parquet"))) if raw_lhb.exists() else 0
    print(f"\n  raw 层：{'有' if n_raw else '没有'}（龙虎榜 {n_raw} 个年度文件）")

    if not miss:
        print("\n数据齐全，可以直接跑：")
        print("  ./.venv/Scripts/python.exe scripts/16_daily_forecast.py --date 2026-11-25")
        return 0

    if args.pipeline:
        print("\n" + PIPELINE)
        return 0

    if args.download:
        rc = download()
        if rc == 0:
            _, still = status()
            if still:
                print(f"\n[警告] 解压后仍缺 {still}，压缩包内容可能不全")
                return 1
            print("\n完成。接着跑：")
            print("  ./.venv/Scripts/python.exe scripts/16_daily_forecast.py --date 2026-11-25")
        return rc

    print("\n缺数据，两条路选一条：")
    print("  A 下成品数据集（只改模型/回测，够用）")
    print("      ./.venv/Scripts/python.exe scripts/00_get_data.py --download")
    print("  B 自己重跑管线（改特征/加数据源，必须走这条）")
    print("      ./.venv/Scripts/python.exe scripts/00_get_data.py --pipeline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
