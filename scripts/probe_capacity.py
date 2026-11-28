"""测试 baostock 5 分钟线的历史深度与回填速度，回答"能不能建自己的数据库"。"""
import os
import time

import baostock as bs
import pandas as pd


def main():
    bs.login()

    print("=== [1] 历史深度：浦发银行 sh.600000 各年份 5 分钟线 ===", flush=True)
    for yr in [1999, 2005, 2010, 2015, 2020, 2023]:
        t0 = time.time()
        rs = bs.query_history_k_data_plus(
            "sh.600000", "date,time,close", f"{yr}-06-01", f"{yr}-06-10", "5", "3"
        )
        n = 0
        while rs.error_code == "0" and rs.next():
            n += 1
        print(f"  {yr}年6月上旬: {n:>4} 行 | 耗时 {time.time()-t0:.1f}s", flush=True)

    print("\n=== [2] 单票 3 年回填（按年分段拉取）===", flush=True)
    os.makedirs("data/raw", exist_ok=True)
    chunks = []
    total_t = 0.0
    for y0, y1 in [("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31"), ("2026-01-01", "2026-11-26")]:
        t0 = time.time()
        rs = bs.query_history_k_data_plus(
            "sh.600814", "date,time,open,high,low,close,volume,amount", y0, y1, "5", "3"
        )
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        el = time.time() - t0
        total_t += el
        df = pd.DataFrame(rows, columns=rs.fields)
        chunks.append(df)
        print(f"  {y0[:4]}: {len(df):>6,} 行 | {el:.1f}s", flush=True)

    full = pd.concat(chunks, ignore_index=True)
    path = "data/raw/test_600814.parquet"
    full.to_parquet(path, index=False)
    sz = os.path.getsize(path) / 1024 / 1024

    print(f"\n  合计 {len(full):,} 行 | 总耗时 {total_t:.1f}s | parquet {sz:.2f} MB")
    print(f"  日期范围 {full.date.min()} ~ {full.date.max()} | 交易日 {full.date.nunique()}")
    print(f"  日均 bar 数 {len(full)/max(full.date.nunique(),1):.1f}（应为 48）", flush=True)

    print("\n=== [3] 规模推算 ===", flush=True)
    n_stock = 1800
    print(f"  主板龙虎榜去重股票按 {n_stock} 只估算：")
    print(f"    总行数   ≈ {n_stock*len(full)/1e6:.1f} 百万行")
    print(f"    磁盘占用 ≈ {n_stock*sz/1024:.2f} GB")
    print(f"    串行耗时 ≈ {n_stock*total_t/3600:.1f} 小时（按 {total_t:.0f}s/只）")

    bs.logout()


if __name__ == "__main__":
    main()
