"""Step 2: 回填 2020-2026 主板龙虎榜股票的 5 分钟线。

策略：把每只票的上榜日扩展成 ±PAD 天的窗口并合并相邻区间，
      每个区间一次请求 —— 比按整年拉省 60% 的请求数。
      相比于按全年拉取再过滤，返回行数从 11616 降到几百。

断点续传：以 parquet 文件存在为准（一只票一个文件），中断重跑自动跳过。
输出：data/raw/minute/{sh.600814}.parquet

注意（2026-12-02）：以前这里按 reason_type 只拉「涨幅偏离7」的票，导致现有库里
43% 的样本没有封板特征（换手率榜缺 71%、跌幅榜缺 92%）。过滤已删除，但**已有文件
只包含单日涨幅榜那几天的窗口**，21 的增量只补最新一天，不会回头补历史。
要把历史补齐必须删掉这些文件重拉（3,250 只 × 区间，几小时）。那不是修 bug，
是改特征值 —— 会改变所有 s_* 特征、需要重训，和冻结批一起做。
"""
import socket
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import baostock as bs
import pandas as pd

socket.setdefaulttimeout(25)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "minute"
META = ROOT / "data" / "meta"
OUT.mkdir(parents=True, exist_ok=True)

PAD = 7
SLEEP = 0.2
RELOGIN_EVERY = 400
FIELDS = "date,time,open,high,low,close,volume,amount"


def login_retry(max_attempt=5):
    for i in range(max_attempt):
        lg = bs.login()
        if lg.error_code == "0":
            return True
        print(f"    login 失败({lg.error_code})，{8*(i+1)}s 后重试", flush=True)
        time.sleep(8 * (i + 1))
    return False


def merge_windows(dates: list[str], pad: int = PAD) -> list[tuple[str, str]]:
    """上榜日 -> 合并后的连续区间 [(start, end)]"""
    spans = []
    for d in sorted(dates):
        dt = datetime.strptime(d, "%Y-%m-%d")
        spans.append((dt - timedelta(days=pad), dt + timedelta(days=pad)))
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1] + timedelta(days=1):
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return [(s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")) for s, e in merged]


def fetch_range(code: str, start: str, end: str, max_attempt=3):
    for attempt in range(max_attempt):
        try:
            rs = bs.query_history_k_data_plus(code, FIELDS, start, end, "5", "3")
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if rs.error_code != "0":
                raise RuntimeError(f"err {rs.error_code}")
            return pd.DataFrame(rows, columns=rs.fields)
        except Exception:
            if attempt == max_attempt - 1:
                return None
            time.sleep(6 * (attempt + 1))
            login_retry(2)
    return None


def main():
    lhb = pd.read_parquet(ROOT / "data" / "raw" / "lhb" / "lhb_main_board.parquet")
    # 不要按 reason_type 过滤。以前这里只留「涨幅偏离7」，那是核心池单日榜的
    # 子集；实盘走全池后，候选里还有换手率榜、振幅榜、跌幅榜、三日榜。
    # 只拉单日榜的结果是封板特征（s_*）缺掉约 40% 的样本 —— 三日榜占核心池 59.6%，
    # 而那些票的分钟线一条都没有，05 组装时 s_ 列整片为空。
    lhb["上榜日"] = lhb["上榜日"].astype(str)
    lhb["bs_code"] = lhb["代码"].map(lambda c: ("sh." if c.startswith("6") else "sz.") + c)

    plans = []
    for code, g in lhb.groupby("bs_code"):
        if (OUT / f"{code}.parquet").exists():
            continue
        windows = merge_windows(g["上榜日"].unique().tolist())
        plans.append((code, windows, len(g)))

    done = len(list(OUT.glob("*.parquet")))
    print(f"股票池 {lhb['bs_code'].nunique()} 只 | 已完成 {done} | 待拉 {len(plans)} "
          f"| 总区间数 {sum(len(w) for _, w, _ in plans)}", flush=True)
    if not plans:
        print("全部完成")
        return

    if not login_retry():
        print("login 失败，退出")
        sys.exit(1)

    t0 = time.time()
    ok = fail = req = 0
    fail_list = []

    for i, (code, windows, n_lhb) in enumerate(plans, 1):
        frames = []
        bad = False
        for s, e in windows:
            bars = fetch_range(code, s, e)
            req += 1
            if bars is None:
                bad = True
                continue
            if not bars.empty:
                frames.append(bars)
            time.sleep(SLEEP)

        if bad or not frames:
            fail += 1
            fail_list.append(code)
        else:
            df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "time"])
            for col in ("open", "high", "low", "close", "volume", "amount"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["code"] = code
            df.sort_values(["date", "time"], inplace=True)
            df.to_parquet(OUT / f"{code}.parquet", index=False)
            ok += 1

        if i % 25 == 0 or i == len(plans):
            el = (time.time() - t0) / 60
            rate = i / el if el > 0 else 0
            eta = (len(plans) - i) / max(rate, 0.01)
            print(f"[{i}/{len(plans)}] ok={ok} fail={fail} req={req} | "
                  f"{rate:.1f} 只/分 | 剩余 {eta:.0f} 分", flush=True)

        if req >= RELOGIN_EVERY:
            req = 0
            bs.logout()
            time.sleep(0.5)
            login_retry()

    bs.logout()
    print(f"\n完成：成功 {ok} 只，失败 {fail} 只，耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
    if fail_list:
        print(f"失败示例: {fail_list[:20]}", flush=True)
        print("（重跑脚本会自动重试这些）", flush=True)


if __name__ == "__main__":
    main()
