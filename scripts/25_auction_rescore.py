r"""Step 25: 09:25:05 竞价实时重打分 CLI 入口（同时供量化主控定时任务自动调用）。

用法：
    .\.venv\Scripts\python.exe scripts\25_auction_rescore.py --live     # 交易日 09:25:05 实时拉取竞价重打分
    .\.venv\Scripts\python.exe scripts\25_auction_rescore.py --replay   # 盘后/休市回放最近交易日结果
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.v2_engine import run_0925_rescore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="拉取实时 09:25 集合竞价开盘价重打分")
    ap.add_argument("--replay", action="store_true", help="回放最近交易日（休市测试用）")
    ap.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    args = ap.parse_args()

    mode = "live" if args.live else "replay"
    res = run_0925_rescore(mode=mode, save_signal=True)
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
        return

    print(f"=== V2 09:25 竞价选股 ({res['mode_label']}) ===", flush=True)
    print(f"数据日 {res['data_day']} -> 目标日 {res['target_day']} | 耗时 {res['elapsed_sec']}s")
    print(res["health_text"])
    if res["warnings"]:
        for w in res["warnings"]:
            print(f"[警告] {w}")
    if not res["picks"]:
        print("今日无同时满足「q180 >= 95% 且 09:25开盘 <= -2%」的标的，建议空仓观望。")
    else:
        print(f"\n精选 Top {len(res['picks'])}（单票上限 {res['sizing']['effective_slot_pct']}%）：")
        for p in res["picks"]:
            print(f"  #{p['rank']} {p['code']} {p['name']:<6s} | 开盘 {p['open_price']} ({p['t1_gap_pct']:+.2f}%) | "
                  f"09:26-09:29 限价单 {p['limit_buy_price']} | 仓位 {p['slot_alloc_pct']}% | "
                  f"分位 {p['q180_pct']}% | {p['action']}")


if __name__ == "__main__":
    main()
