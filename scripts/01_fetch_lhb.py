"""Step 1: 拉取 2020-2026 龙虎榜明细，产出主板股票池。

断点续传：某年的 parquet 已存在则跳过。
输出：
  data/raw/lhb/lhb_{year}.parquet   原始明细
  data/meta/universe_main_board.csv 去重后的主板股票清单（供 step 2 用）
"""
import os
import sys
import time
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "lhb"
META = ROOT / "data" / "meta"
RAW.mkdir(parents=True, exist_ok=True)
META.mkdir(parents=True, exist_ok=True)

YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
END_2026 = "20261126"


def is_main_board(code: str) -> bool:
    return code.startswith(("600", "601", "603", "605", "000", "001", "002"))


def fetch_year(year: int) -> pd.DataFrame | None:
    fp = RAW / f"lhb_{year}.parquet"
    if fp.exists():
        df = pd.read_parquet(fp)
        print(f"  [{year}] 已存在，{len(df)} 条，跳过", flush=True)
        return df

    start = f"{year}0101"
    end = END_2026 if year == 2026 else f"{year}1231"

    for attempt in range(4):
        try:
            df = ak.stock_lhb_detail_em(start_date=start, end_date=end)
            if df is None or len(df) == 0:
                print(f"  [{year}] 返回空", flush=True)
                return None
            df["year"] = year
            df.to_parquet(fp, index=False)
            print(f"  [{year}] 拉到 {len(df):,} 条", flush=True)
            return df
        except Exception as e:
            wait = 10 * (attempt + 1)
            print(f"  [{year}] 第 {attempt+1} 次失败: {type(e).__name__}，{wait}s 后重试", flush=True)
            time.sleep(wait)

    print(f"  [{year}] 放弃", flush=True)
    return None


def main():
    print("=== Step 1: 龙虎榜明细 ===", flush=True)
    frames = []
    for y in YEARS:
        df = fetch_year(y)
        if df is not None:
            frames.append(df)
        time.sleep(2)

    if not frames:
        print("没有任何数据，退出")
        sys.exit(1)

    all_lhb = pd.concat(frames, ignore_index=True)
    all_lhb["代码"] = all_lhb["代码"].astype(str).str.zfill(6)

    print(f"\n原始合计 {len(all_lhb):,} 条，覆盖 {all_lhb['上榜日'].nunique()} 个交易日")

    # --- 筛选主板 ---
    mb = all_lhb[all_lhb["代码"].map(is_main_board)].copy()
    print(f"主板        {len(mb):,} 条")

    # 剔除退市整理期
    before = len(mb)
    mb = mb[~mb["上榜原因"].astype(str).str.contains("退市整理", na=False)]
    print(f"剔除退市整理 {before - len(mb):,} 条 → {len(mb):,}")

    # ST 单独标记，不在这里删除（7/6 前后口径不同，留给特征层处理）
    mb["is_st"] = mb["名称"].astype(str).str.contains("ST", case=False, na=False).astype(int)
    print(f"其中 ST 标记 {mb['is_st'].sum():,} 条")

    # --- 上榜原因归类 ---
    def reason_type(r: str) -> str:
        r = str(r)
        if "7%" in r and "涨幅" in r:
            return "涨幅偏离7"
        if "20%" in r and "涨幅" in r:
            return "涨幅偏离20"
        if "换手率" in r:
            return "换手率20"
        if "振幅" in r:
            return "振幅"
        if "跌幅" in r:
            return "跌幅偏离"
        return "其他"

    mb["reason_type"] = mb["上榜原因"].map(reason_type)
    print("\n上榜原因分布：")
    print(mb["reason_type"].value_counts().to_string())

    # --- 股票池 ---
    universe = (
        mb.groupby("代码")
        .agg(名称=("名称", "last"), 上榜次数=("上榜日", "count"),
             首次=("上榜日", "min"), 末次=("上榜日", "max"))
        .reset_index()
        .sort_values("上榜次数", ascending=False)
    )
    universe["market"] = universe["代码"].map(lambda c: "sh" if c.startswith("6") else "sz")
    universe["bs_code"] = universe["market"] + "." + universe["代码"]
    universe.to_csv(META / "universe_main_board.csv", index=False, encoding="utf-8-sig")

    print(f"\n主板去重股票 {len(universe)} 只")
    print(f"写入 {META / 'universe_main_board.csv'}")

    # 保存筛选后的龙虎榜（step 3 做特征时用）
    mb.to_parquet(RAW / "lhb_main_board.parquet", index=False)
    print(f"主板龙虎榜明细 {len(mb):,} 条 → data/raw/lhb/lhb_main_board.parquet")


if __name__ == "__main__":
    main()
