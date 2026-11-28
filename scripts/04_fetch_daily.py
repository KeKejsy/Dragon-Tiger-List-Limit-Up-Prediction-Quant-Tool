"""Step 4: 回填主板日线（不复权）。

数据源选东财 `stock_zh_a_hist_em` 而不是 baostock：
实测东财 1672 行 0.13 秒，baostock 同样内容 30 秒（慢 230 倍），且 baostock 匿名配额随时会被掐。

输出
  data/raw/daily/{code}.parquet     一只票一个文件，原始字段 + 派生的 preclose
  data/raw/daily/_manifest.csv      抓取清单，断点续传靠它

字段约定
  不复权。涨停判定、收益率、标签一律用这套价格。
  复权价由下游用 `涨跌幅` 链式累乘得到（东财的涨跌幅已经是除权调整后的口径），
  所以不需要再拉一份前复权。

用法
  python scripts/04_fetch_daily.py            # 全量（3250 只，约 30-40 分钟）
  python scripts/04_fetch_daily.py --limit 5  # 冒烟测试
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

META = ROOT / "data" / "meta"
OUT = ROOT / "data" / "raw" / "daily"
OUT.mkdir(parents=True, exist_ok=True)
MANIFEST = OUT / "_manifest.csv"

START, END = "20200101", "20261126"
SLEEP = 0.45          # 请求间隔。东财约百次密集请求后触发限流，0.45s 实测安全
MIN_ROWS = 60         # 少于这个行数视为异常（次新股可能真的少，单独标记）
PCT_TOL = 0.05        # 涨跌幅与 (收盘/preclose-1) 的允许偏差（百分点）

RENAME = {
    "日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
    "成交量": "volume", "成交额": "amount", "振幅": "amplitude",
    "涨跌幅": "pct_chg", "涨跌额": "chg", "换手率": "turn",
}


def fetch_one(code: str) -> tuple[pd.DataFrame | None, str]:
    """拉单只日线。返回 (df, status)。status ∈ ok/warn/empty/ratelimit/error

    遇到限流立刻返回，不在同一只票上死磕——重试只会把限流拖得更久。
    由主循环统一降温，并把这只票留给下一轮（manifest 里不会记成已完成）。
    """
    import akshare as ak

    try:
        raw = ak.stock_zh_a_hist_em(
            symbol=code, period="daily", start_date=START, end_date=END, adjust=""
        )
        if raw is None or len(raw) == 0:
            return None, "empty"

        df = raw.rename(columns=RENAME)
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["code"] = code
        df["preclose"] = (df["close"] - df["chg"]).round(4)
        df = df.drop(columns=["股票代码"], errors="ignore")

        cols = ["code", "date", "open", "high", "low", "close", "preclose",
                "volume", "amount", "amplitude", "pct_chg", "chg", "turn"]
        df = df[[c for c in cols if c in df.columns]]

        # 一致性校验：涨跌幅必须等于 收盘/preclose-1（东财四舍五入到 2 位）
        calc = (df["close"] / df["preclose"] - 1) * 100
        dev = float((calc - df["pct_chg"]).abs().max())
        if dev > PCT_TOL:
            return df, f"warn:pct_dev={dev:.3f}"
        if len(df) < MIN_ROWS:
            return df, f"warn:rows={len(df)}"
        return df, "ok"
    except Exception as e:
        name = type(e).__name__
        if "RateLimit" in name or "Limit" in name:
            return None, "ratelimit"
        return None, f"error:{name}"


def load_manifest() -> pd.DataFrame:
    if MANIFEST.exists():
        return pd.read_csv(MANIFEST, dtype={"code": str})
    return pd.DataFrame(columns=["code", "rows", "start", "end", "status", "fetched_at"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 只，用于冒烟")
    ap.add_argument("--sleep", type=float, default=SLEEP, help="请求间隔秒数")
    args = ap.parse_args()
    global SLEEP
    SLEEP = args.sleep

    uni = pd.read_csv(META / "universe_main_board.csv", dtype={"代码": str})
    codes = uni["代码"].str.zfill(6).tolist()

    man = load_manifest()
    done = set(man.loc[man["status"].str.startswith(("ok", "warn", "empty"), na=False), "code"])
    # 中途被 kill 时文件已落盘但没进 manifest，也算完成，避免重复请求
    done |= {p.stem for p in OUT.glob("*.parquet")}
    todo = [c for c in codes if c not in done]
    if args.limit:
        todo = todo[: args.limit]

    print(f"=== Step 4: 日线回填 ===", flush=True)
    print(f"股票池 {len(codes)} 只 | 已完成 {len(done)} | 本轮 {len(todo)}", flush=True)
    if not todo:
        print("没有待处理的股票")
        return

    recs, t_start, ok, warn, fail, cool = [], time.time(), 0, 0, 0, 0
    for i, code in enumerate(todo, 1):
        df, status = fetch_one(code)
        if df is not None:
            df.to_parquet(OUT / f"{code}.parquet", index=False)
            rec = dict(code=code, rows=len(df), start=df["date"].min(), end=df["date"].max(),
                       status=status, fetched_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            ok += status == "ok"
            warn += status.startswith("warn")
        elif status == "ratelimit":
            # 不写 manifest，下一轮自动重取
            cool += 1
            rec = None
            wait = 300 if cool < 3 else 600
            print(f"  [{i}/{len(todo)}] {code} 触发限流（第 {cool} 次），整体cooldown {wait}s",
                  flush=True)
            if cool >= 5:
                print("  连续 5 次限流，本轮到此为止。已完成的都在 manifest 里，稍后重跑即可。", flush=True)
                break
            time.sleep(wait)
            continue
        else:
            rec = dict(code=code, rows=0, start=None, end=None, status=status,
                       fetched_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            fail += status.startswith("error")
        if rec:
            recs.append(rec)
            cool = 0        # 成功即重置连续限流计数

        if i % 50 == 0 or str(status).startswith("error"):
            el = time.time() - t_start
            eta = el / i * (len(todo) - i) / 60
            print(f"  [{i}/{len(todo)}] ok={ok} warn={warn} fail={fail} "
                  f"| {el/i:.2f}s/只 | 剩余约 {eta:.0f} 分钟", flush=True)

        if str(status).startswith("error"):
            time.sleep(60)   # 非限流类错误，降一点温
        else:
            time.sleep(SLEEP)

    man = pd.concat([man, pd.DataFrame(recs)], ignore_index=True)
    man.to_csv(MANIFEST, index=False, encoding="utf-8")

    print(f"\n完成：ok={ok} warn={warn} fail={fail} | 总耗时 {(time.time()-t_start)/60:.1f} 分钟")
    print(f"清单 {MANIFEST}")
    if warn:
        print("有 warn 的股票需要人工看一眼：")
        print(man[man["status"].str.startswith("warn")].tail(20).to_string(index=False))


if __name__ == "__main__":
    main()
