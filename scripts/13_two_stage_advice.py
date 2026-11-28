"""双时点建议：给定交易日，输出 14:40 观察池 + 龙虎榜后的明日条件单参数。

用法
    ./.venv/Scripts/python.exe scripts/13_two_stage_advice.py --date 2026-11-26

限制（必须知道）
    本脚本用本地已回填的分钟线，只覆盖「历史曾上榜」的股票。
    真正的 14:40 盘中扫描要用实时行情快照（`ak.stock_zh_a_spot_em`）拿全市场涨幅，
    否则会漏掉当天首次上榜的票。回测用历史分钟线是可以的，实盘必须换数据源。
"""
import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.advice.two_stage import post_lhb_plan, tail_scan  # noqa: E402

MIN_DIR = "data/raw/minute"
DAILY_DIR = "data/raw/daily"


def load_day(trade_date: str) -> tuple[pd.DataFrame, dict]:
    """把当日所有可用的分钟线和前收盘价捞出来。"""
    frames, preclose = [], {}
    for fp in glob.glob(f"{MIN_DIR}/*.parquet"):
        bs = os.path.basename(fp)[:-8]
        code = bs.split(".")[-1]
        try:
            m = pd.read_parquet(fp)
        except Exception:
            continue
        m["date"] = m["date"].astype(str)
        day = m[m["date"] == trade_date]
        if day.empty:
            continue
        try:
            dl = pd.read_parquet(f"{DAILY_DIR}/{code}.parquet")
            dl["date"] = dl["date"].astype(str)
            row = dl[dl["date"] == trade_date]
            if row.empty:
                continue
            preclose[code] = float(row.iloc[0]["preclose"])
        except Exception:
            continue
        # 分钟线里的 code 是 'sh.600103' 这种带前缀的，统一成 6 位
        day = day.copy()
        day["code"] = day["code"].astype(str).str.split(".").str[-1].str.zfill(6)
        frames.append(day[["code", "time", "open", "high", "low", "close", "amount"]])

    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), preclose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-11-26", help="交易日 YYYY-MM-DD")
    ap.add_argument("--top", type=int, default=8, help="每档展示几个")
    ap.add_argument("--budget", type=float, default=10000, help="单笔预算（元）")
    args = ap.parse_args()

    print(f"=== 双时点建议　{args.date} ===\n")

    minute_day, preclose = load_day(args.date)
    if minute_day.empty:
        print("当日无分钟线数据（可能未回填或非交易日）")
        return
    print(f"本地可扫描：{minute_day['code'].nunique()} 只（仅历史曾上榜的股票）\n")

    # ---------- 阶段 A：14:40 ----------
    pool = tail_scan(minute_day, preclose, args.date)
    a = pool[pool["watch_level"] == "A"]
    b = pool[pool["watch_level"] == "B"]

    print("─" * 62)
    print("【14:40】观察池 —— 此时只建名单，不下单")
    print("─" * 62)
    print(f"  A 级（已封板，买不到，重点盯明日低开）：{len(a)} 只")
    if not a.empty:
        print(a.head(args.top)[["code", "pct_1440", "amt_1440_yi"]].to_string(index=False))
    print(f"\n  B 级（涨 5~7%，隔夜期望略正但多数不会上榜，只作备选）：{len(b)} 只")
    if not b.empty:
        print(b.head(args.top)[["code", "pct_1440", "amt_1440_yi"]].to_string(index=False))

    print("\n  说明：A 级股票此刻封死，买不到。它们的用途是进明日的低开观察池。")
    print("        B 级可以买，但 14:40 涨幅 5~7% 的票全市场命中上榜只有 1.4%，绝大多数次日低开。")

    # ---------- 阶段 B：龙虎榜后 ----------
    print("\n" + "─" * 62)
    print("【18:00 龙虎榜后】明日条件单参数")
    print("─" * 62)

    lhb = pd.read_parquet("data/raw/lhb/lhb_main_board.parquet")
    lhb["上榜日"] = pd.to_datetime(lhb["上榜日"]).dt.strftime("%Y-%m-%d")
    today = lhb[lhb["上榜日"] == args.date].drop_duplicates("代码")

    if today.empty:
        print("  当日无主板龙虎榜记录")
        return

    # T 日收盘价：从日线取
    rows = []
    for _, r in today.iterrows():
        code = r["代码"]
        try:
            dl = pd.read_parquet(f"{DAILY_DIR}/{code}.parquet")
            dl["date"] = dl["date"].astype(str)
            row = dl[dl["date"] == args.date]
            if row.empty:
                continue
            rows.append(dict(code=code, name=r.get("名称", ""),
                             close=float(row.iloc[0]["close"]),
                             pct=float(row.iloc[0]["pct_chg"]),
                             net_yi=round(float(r["龙虎榜净买额"]) / 1e8, 2),
                             reason=str(r["上榜原因"])[:28]))
        except Exception:
            continue

    if not rows:
        print("  日线缺当日数据，无法给触发价")
        return

    cand = pd.DataFrame(rows)
    # 只保留 T 日封板的（涨幅≥9.5 或 ST 5% 档），这是实测有效的那一档
    cand["T日封板"] = ((cand["pct"] >= 9.5) | cand["pct"].between(4.6, 5.4)).astype(int)
    cand = cand.sort_values(["T日封板", "net_yi"], ascending=[False, False])

    print(f"  当日主板上榜 {len(cand)} 只，其中 T 日封板 {int(cand['T日封板'].sum())} 只"
          f"（只有封板的那批，低开反弹期望才为正）\n")

    for _, r in cand.head(args.top).iterrows():
        if r["T日封板"]:
            p = post_lhb_plan(r["close"], r["code"], r["name"], budget=args.budget)
            print(f"  {r['code']} {r['name'][:6]:<6} T收 {r['close']:>6.2f} "
                  f"净买 {r['net_yi']:>5.2f}亿 | 触发 {p['触发价']:>6.2f} "
                  f"跌停 {p['跌停价']:>6.2f} {p['可买股数']:>4}股 | {r['reason']}")
        else:
            print(f"  {r['code']} {r['name'][:6]:<6} T收 {r['close']:>6.2f} "
                  f"净买 {r['net_yi']:>5.2f}亿 | 未封板，不参与 | {r['reason']}")

    print("\n  规则：明日开盘价 ≤ 触发价才买，否则放弃；一字跌停无法成交，直接跳过。")
    print("        最早 T+2 卖出（A 股 T+1）。单笔期望 +0.53%，扣成本 +0.18%。")


if __name__ == "__main__":
    main()
