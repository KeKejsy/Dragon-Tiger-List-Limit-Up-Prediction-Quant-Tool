"""Step 1b: 按年份批量分页或每日增量拉取东财龙虎榜买卖前五营业部席位明细。

用法
    # 全历史拉取（首次建库 / 按年断点续传）
    python scripts/01b_fetch_lhb_seats.py

    # 18:30 盘后每日增量拉取（仅拉取本地最新日回看 2 天 ~ 今日，约 1~3 秒）
    python scripts/01b_fetch_lhb_seats.py --incremental

    # 指定区间手动补拉
    python scripts/01b_fetch_lhb_seats.py --incremental --start 2026-12-01 --end 2026-12-24

严防未来数据泄漏
    接口返回的 RISE_PROBABILITY_3DAY / TOTAL_BUYER_SALESTIMES_3DAY 是东财当前时刻的
    全历史静态胜率快照（含未来表现），在请求字段与落盘环节均显式排除，绝不保存！
    所有席位历史溢价特征一律由 src/features/seats.py 基于 < 当日已结算样本严格因果自算。

输出
    data/raw/lhb/seats_buy_{year}.parquet
    data/raw/lhb/seats_sell_{year}.parquet
    data/raw/lhb/lhb_seats_main_board.parquet  （合并去重后的主板买卖席位总表）
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
import argparse
import sys
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/lhb"
RAW.mkdir(parents=True, exist_ok=True)
MASTER_FP = RAW / "lhb_seats_main_board.parquet"

URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
REPORTS = {
    "buy": ("RPT_BILLBOARD_DAILYDETAILSBUY", "BUY"),
    "sell": ("RPT_BILLBOARD_DAILYDETAILSSELL", "SELL"),
}
KEEP_RAW = [
    "SECURITY_CODE", "TRADE_DATE", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME",
    "EXPLANATION", "BUY", "SELL", "NET", "TOTAL_BUYRIO", "TOTAL_SELLRIO",
]
KEEP_COLS = [
    "代码", "上榜日", "side", "席位代码", "营业部名称", "上榜原因",
    "买入额", "卖出额", "净额", "买入占总成交比", "卖出占总成交比",
]
PAGE_SIZE = 500
WORKERS = 4


def _build_year_spans() -> list[tuple[int, str, str]]:
    today = date.today()
    spans: list[tuple[int, str, str]] = [(2020, "2020-06-01", "2020-12-31")]
    for y in range(2021, today.year + 1):
        end = today.strftime("%Y-%m-%d") if y == today.year else f"{y}-12-31"
        spans.append((y, f"{y}-01-01", end))
    return spans


def is_main_board(code: str) -> bool:
    return str(code).zfill(6).startswith(("600", "601", "603", "605", "000", "001", "002"))


def _fetch_page(report_name: str, sort_col: str, start: str, end: str, page: int) -> tuple[int, list[dict]]:
    params = {
        "reportName": report_name,
        "columns": ",".join(KEEP_RAW),
        "filter": f"(TRADE_DATE>='{start}')(TRADE_DATE<='{end}')",
        "pageNumber": str(page),
        "pageSize": str(PAGE_SIZE),
        "sortTypes": "-1,1",
        "sortColumns": f"TRADE_DATE,{sort_col}",
        "source": "WEB",
        "client": "WEB",
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    last_err = None
    for attempt in range(5):
        try:
            r = requests.get(URL, params=params, headers=headers, timeout=20)
            r.raise_for_status()
            js = r.json()
            res = js.get("result")
            if not res:
                return 0, []
            return int(res.get("pages", 0)), res.get("data") or []
        except Exception as e:
            last_err = e
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"Page {page} failed after retries: {last_err}")


def normalize_seat_rows(rows: list[dict], side: str) -> pd.DataFrame:
    """将东财原始行清洗为主板席位标准表（显式剔除任何未来快照列）。"""
    if not rows:
        return pd.DataFrame(columns=KEEP_COLS)
    df = pd.DataFrame(rows)
    if "SECURITY_CODE" not in df.columns or "TRADE_DATE" not in df.columns:
        return pd.DataFrame(columns=KEEP_COLS)
    df["代码"] = df["SECURITY_CODE"].astype(str).str.zfill(6)
    df = df[df["代码"].map(is_main_board)].copy()
    if df.empty:
        return pd.DataFrame(columns=KEEP_COLS)
    df["上榜日"] = pd.to_datetime(df["TRADE_DATE"]).dt.strftime("%Y-%m-%d")
    df["side"] = side
    df = df.rename(columns={
        "OPERATEDEPT_CODE": "席位代码",
        "OPERATEDEPT_NAME": "营业部名称",
        "EXPLANATION": "上榜原因",
        "BUY": "买入额",
        "SELL": "卖出额",
        "NET": "净额",
        "TOTAL_BUYRIO": "买入占总成交比",
        "TOTAL_SELLRIO": "卖出占总成交比",
    })
    for c in ("买入额", "卖出额", "净额", "买入占总成交比", "卖出占总成交比"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce").fillna(0.0)
    for c in ("席位代码", "营业部名称", "上榜原因"):
        df[c] = df.get(c, "").fillna("").astype(str)
    return df[KEEP_COLS].drop_duplicates().reset_index(drop=True)


def fetch_side_range(side: str, start: str, end: str, label: str = "") -> pd.DataFrame:
    """按日期区间分页抓取单边（buy/sell）主板席位明细。"""
    rep, sort_col = REPORTS[side]
    tag = label or f"{side:<4s} {start}~{end}"
    t0 = time.time()
    pages, rows0 = _fetch_page(rep, sort_col, start, end, 1)
    if pages == 0:
        print(f"  [{tag}] 无新数据", flush=True)
        return pd.DataFrame(columns=KEEP_COLS)

    all_rows = list(rows0)
    if pages > 1:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = {ex.submit(_fetch_page, rep, sort_col, start, end, p): p
                    for p in range(2, pages + 1)}
            done = 1
            for fut in as_completed(futs):
                _, r_page = fut.result()
                all_rows.extend(r_page)
                done += 1
                if done % 50 == 0 or done == pages:
                    print(f"    [{tag}] {done}/{pages} 页 ({time.time()-t0:.1f}s)", flush=True)

    df = normalize_seat_rows(all_rows, side)
    print(f"  [{tag}] 抓取主板席位 {len(df):,} 条（{df['上榜日'].nunique()} 日，{time.time()-t0:.1f}s）", flush=True)
    return df


def merge_incremental_seats(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    """按 (side, 上榜日) 幂等替换合并：保留历史日，用新拉取日覆盖修订，避免重复行。"""
    if existing is None or existing.empty:
        base = pd.DataFrame(columns=KEEP_COLS)
    else:
        base = existing[KEEP_COLS].copy()
        base["代码"] = base["代码"].astype(str).str.zfill(6)
        base["上榜日"] = pd.to_datetime(base["上榜日"]).dt.strftime("%Y-%m-%d")

    if incoming is None or incoming.empty:
        return base.drop_duplicates().sort_values(["上榜日", "代码", "side"]).reset_index(drop=True)

    inc = incoming[KEEP_COLS].copy()
    inc["代码"] = inc["代码"].astype(str).str.zfill(6)
    inc["上榜日"] = pd.to_datetime(inc["上榜日"]).dt.strftime("%Y-%m-%d")

    if not base.empty:
        new_keys = set(zip(inc["side"], inc["上榜日"]))
        keep_mask = [k not in new_keys for k in zip(base["side"], base["上榜日"])]
        base = base.loc[keep_mask]

    merged = pd.concat([base, inc], ignore_index=True).drop_duplicates()
    return merged.sort_values(["上榜日", "代码", "side"]).reset_index(drop=True)


def _sync_year_shards(incoming: pd.DataFrame) -> None:
    """将增量行同步回对应年份分片文件，确保分片与总表口径一致。"""
    if incoming.empty:
        return
    inc = incoming.copy()
    inc["_year"] = inc["上榜日"].str.slice(0, 4).astype(int)
    for (side, yr), grp in inc.groupby(["side", "_year"]):
        shard_fp = RAW / f"seats_{side}_{yr}.parquet"
        old_shard = pd.read_parquet(shard_fp) if shard_fp.exists() else pd.DataFrame(columns=KEEP_COLS)
        updated = merge_incremental_seats(old_shard, grp[KEEP_COLS])
        updated.to_parquet(shard_fp, index=False)


def run_incremental(start: str | None = None, end: str | None = None, lookback_days: int = 2) -> pd.DataFrame:
    """执行每日增量拉取并合并写入主表与年度分片。"""
    t0 = time.time()
    today_s = end or date.today().strftime("%Y-%m-%d")
    existing = pd.read_parquet(MASTER_FP) if MASTER_FP.exists() else pd.DataFrame(columns=KEEP_COLS)

    if start is None:
        if existing.empty:
            print("本地无历史席位总表，自动转为全历史拉取...", flush=True)
            return run_full()
        max_dt = pd.to_datetime(existing["上榜日"]).max().date()
        start_dt = max_dt - timedelta(days=max(0, lookback_days))
        start = start_dt.strftime("%Y-%m-%d")

    if start > today_s:
        print(f"席位明细已最新（start={start} > end={today_s}），无需拉取", flush=True)
        return existing

    print(f"=== Step 1b [增量]: 拉取龙虎榜席位明细 {start} ~ {today_s} ===", flush=True)
    inc_frames = []
    for side in ("buy", "sell"):
        part = fetch_side_range(side, start, today_s, label=f"{side:<4s} 增量")
        if len(part):
            inc_frames.append(part)

    if not inc_frames:
        print(f"区间 {start} ~ {today_s} 无新增席位记录，保持本地表不变（max={existing['上榜日'].max() if len(existing) else 'NA'}）", flush=True)
        return existing

    incoming = pd.concat(inc_frames, ignore_index=True)
    merged = merge_incremental_seats(existing, incoming)
    merged.to_parquet(MASTER_FP, index=False)
    _sync_year_shards(incoming)

    print(
        f"增量完成：新增/更新 {len(incoming):,} 条（{incoming['上榜日'].min()} ~ {incoming['上榜日'].max()}）"
        f"| 总表 {len(merged):,} 条，最新日 {merged['上榜日'].max()} | 耗时 {time.time()-t0:.1f}s",
        flush=True,
    )
    return merged


def fetch_side_year(side: str, year: int, start: str, end: str) -> pd.DataFrame:
    fp = RAW / f"seats_{side}_{year}.parquet"
    cur_year = date.today().year
    if fp.exists() and year < cur_year:
        df = pd.read_parquet(fp)
        print(f"  [{side:<4s} {year}] 已存在 {len(df):,} 条，跳过", flush=True)
        return df

    df = fetch_side_range(side, start, end, label=f"{side:<4s} {year}")
    if len(df):
        df.to_parquet(fp, index=False)
    elif fp.exists():
        df = pd.read_parquet(fp)
    return df


def run_full() -> pd.DataFrame:
    t_all = time.time()
    print("=== Step 1b [全量]: 批量拉取龙虎榜买卖前五营业部明细 ===", flush=True)
    frames = []
    for year, start, end in _build_year_spans():
        for side in ("buy", "sell"):
            d = fetch_side_year(side, year, start, end)
            if len(d):
                frames.append(d)

    if not frames:
        print("未拉取到任何席位数据")
        sys.exit(1)

    merged = pd.concat(frames, ignore_index=True).drop_duplicates()
    merged = merged.sort_values(["上榜日", "代码", "side"]).reset_index(drop=True)
    merged.to_parquet(MASTER_FP, index=False)
    print(f"\n全部完成：{len(merged):,} 条主板席位记录，覆盖 {merged['上榜日'].nunique()} 个交易日 "
          f"| 最新日 {merged['上榜日'].max()} | 耗时 {(time.time()-t_all)/60:.1f} 分钟 -> {MASTER_FP}", flush=True)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="拉取东财龙虎榜买卖前五席位明细（全量 / 每日增量）")
    parser.add_argument("--incremental", action="store_true", help="仅增量拉取最新缺口日期并合并")
    parser.add_argument("--start", type=str, default=None, help="增量起始日期 YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="增量截止日期 YYYY-MM-DD")
    parser.add_argument("--lookback-days", type=int, default=2, help="增量回看重叠天数（默认 2 天）")
    args = parser.parse_args()

    if args.incremental:
        run_incremental(start=args.start, end=args.end, lookback_days=args.lookback_days)
    else:
        run_full()


if __name__ == "__main__":
    main()
