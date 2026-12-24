"""Step 10b: 离线构建全池 5 分钟微观特征 + 分钟执行价表 + 全主板打板情绪表。

输入（100% 本地现成数据，零网络请求）：
    data/raw/lhb/lhb_main_board.parquet
    data/raw/minute/{sh|sz}.{code}.parquet   (3,225 只)
    data/raw/daily/{code}.parquet            (3,250 只)

输出：
    data/processed/intraday_features.parquet   (code, 上榜日) -> 12 个 m_* 特征
    data/processed/minute_exec_prices.parquet  (code, date)   -> T+1/T+2 真实分钟成交价（仅供回测）
    data/processed/mkt_sentiment.parquet       (上榜日)        -> 13 个 r_* 全主板情绪指标
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.intraday import build_intraday_features, extract_exec_prices  # noqa: E402
from src.features.regime_mkt import aggregate_market_regime, extract_stock_daily_flags  # noqa: E402

RAW_LHB = ROOT / "data/raw/lhb/lhb_main_board.parquet"
RAW_MIN = ROOT / "data/raw/minute"
RAW_DAILY = ROOT / "data/raw/daily"
PROC = ROOT / "data/processed"


def main() -> None:
    t0 = time.time()
    print("=== Step 10b: 构建日内微观特征 + 分钟执行价 + 全主板真实情绪 ===", flush=True)

    lhb = pd.read_parquet(RAW_LHB, columns=["代码", "上榜日"])
    lhb["代码"] = lhb["代码"].astype(str).str.zfill(6)
    lhb["date_str"] = pd.to_datetime(lhb["上榜日"]).dt.strftime("%Y-%m-%d")

    # 每只票的上榜日集合（算 m_* 特征），以及分钟文件全量日期（算 T+1/T+2 执行价）
    lhb_dates_by_code: dict[str, set[str]] = (
        lhb.groupby("代码")["date_str"].apply(set).to_dict()
    )

    intra_parts = []
    exec_parts = []
    min_files = sorted(RAW_MIN.glob("*.parquet"))
    for i, fp in enumerate(min_files, 1):
        stem = fp.stem  # sh.600004
        code = stem.split(".")[-1]
        t_dates = lhb_dates_by_code.get(code)
        if not t_dates:
            continue
        m = pd.read_parquet(fp)
        m["date"] = m["date"].astype(str).str[:10]
        fi = build_intraday_features(m, code, target_dates=t_dates)
        if not fi.empty:
            intra_parts.append(fi)
        # 执行价提取全文件日期（本身只存 ±7天窗口，行数极少，T/T+1/T+2/T+3 全部覆盖）
        fe = extract_exec_prices(m, code, target_dates=None)
        if not fe.empty:
            exec_parts.append(fe)
        if i % 800 == 0 or i == len(min_files):
            print(f"  [minute] {i}/{len(min_files)} ({time.time() - t0:.1f}s)", flush=True)

    intra_df = pd.concat(intra_parts, ignore_index=True)
    intra_df["上榜日"] = pd.to_datetime(intra_df["date"])
    intra_df = intra_df.drop(columns=["date"]).rename(columns={"code": "代码"})
    intra_out = PROC / "intraday_features.parquet"
    intra_df.to_parquet(intra_out, index=False)
    print(f"写入 {intra_out.name}: {len(intra_df):,} 行", flush=True)

    exec_df = pd.concat(exec_parts, ignore_index=True)
    exec_out = PROC / "minute_exec_prices.parquet"
    exec_df.to_parquet(exec_out, index=False)
    print(f"写入 {exec_out.name}: {len(exec_df):,} 行", flush=True)

    t1 = time.time()
    flag_parts = []
    daily_files = sorted(RAW_DAILY.glob("*.parquet"))
    for i, fp in enumerate(daily_files, 1):
        code = fp.stem
        try:
            d = pd.read_parquet(fp)
            fl = extract_stock_daily_flags(d, code)
            if not fl.empty:
                flag_parts.append(fl)
        except Exception:
            continue
        if i % 800 == 0 or i == len(daily_files):
            print(f"  [daily]  {i}/{len(daily_files)} ({time.time() - t1:.1f}s)", flush=True)

    all_flags = pd.concat(flag_parts, ignore_index=True)
    mkt_df = aggregate_market_regime(all_flags)
    mkt_out = PROC / "mkt_sentiment.parquet"
    mkt_df.to_parquet(mkt_out, index=False)
    print(f"写入 {mkt_out.name}: {len(mkt_df):,} 个交易日 | 总耗时 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
