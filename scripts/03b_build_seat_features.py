"""Step 3b: 基于东财买卖前五营业部明细 + 日线真实结算日，构造严格无泄漏的席位特征表。

输入：
    data/raw/lhb/lhb_seats_main_board.parquet
    data/raw/daily/{code}.parquet

输出：
    data/processed/seat_features.parquet   (代码, 上榜日) -> 17 个 st_* 特征
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.seats import SEAT_FEATURES, build_seat_features  # noqa: E402

SEATS_RAW = ROOT / "data/raw/lhb/lhb_seats_main_board.parquet"
DAILY_DIR = ROOT / "data/raw/daily"
OUT_FP = ROOT / "data/processed/seat_features.parquet"


def build_outcomes_for_seats(codes: list[str]) -> pd.DataFrame:
    """从日线构造每只股票每个交易日的真实 T+1 / T+2 结算日期与收益（剔除未复权除权失真）。"""
    parts = []
    for code in codes:
        fp = DAILY_DIR / f"{code}.parquet"
        if not fp.exists():
            continue
        d = pd.read_parquet(fp, columns=["date", "open", "close", "preclose"])
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        for c in ("open", "close", "preclose"):
            d[c] = pd.to_numeric(d[c], errors="coerce")

        o1 = d["open"].shift(-1)
        c1 = d["close"].shift(-1)
        pc1 = d["preclose"].shift(-1)
        d1 = d["date"].shift(-1)

        o2 = d["open"].shift(-2)
        c2 = d["close"].shift(-2)
        pc2 = d["preclose"].shift(-2)
        d2 = d["date"].shift(-2)

        with np.errstate(invalid="ignore", divide="ignore"):
            ex1 = ((o1 / pc1 - 1).abs() > 0.12) | ((c1 / pc1 - 1).abs() > 0.12)
            ex2 = ((o2 / pc2 - 1).abs() > 0.12) | ((c2 / pc2 - 1).abs() > 0.12)
            ok1 = d1.notna() & ((d1 - d["date"]).dt.days <= 10) & (~ex1) & (o1 > 0) & (pc1 > 0)
            ok2 = ok1 & d2.notna() & ((d2 - d["date"]).dt.days <= 15) & (~ex2) & (o2 > 0)

            gap = np.where(ok1, (o1 / pc1 - 1.0) * 100.0, np.nan)
            intraday = np.where(ok1, (c1 / o1 - 1.0) * 100.0, np.nan)
            ret_o1_o2 = np.where(ok2, (o2 / o1 - 1.0) * 100.0, np.nan)

        sub = pd.DataFrame({
            "代码": code,
            "上榜日": d["date"],
            "next_date": np.where(ok1, d1, pd.NaT),
            "t2_date": np.where(ok2, d2, pd.NaT),
            "gap": gap,
            "intraday": intraday,
            "ret_o1_o2": ret_o1_o2,
        })
        sub["next_date"] = pd.to_datetime(sub["next_date"])
        sub["t2_date"] = pd.to_datetime(sub["t2_date"])
        parts.append(sub[sub["next_date"].notna()])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main() -> None:
    t0 = time.time()
    print("=== Step 3b: 构建龙虎榜席位画像特征 ===", flush=True)
    if not SEATS_RAW.exists():
        raise FileNotFoundError(f"未找到 {SEATS_RAW}，请先运行 scripts/01b_fetch_lhb_seats.py")

    seats = pd.read_parquet(SEATS_RAW)
    seats["代码"] = seats["代码"].astype(str).str.zfill(6)
    codes = sorted(seats["代码"].unique())
    print(f"输入席位明细 {len(seats):,} 行，涉及主板股票 {len(codes):,} 只", flush=True)

    outcomes = build_outcomes_for_seats(codes)
    print(f"已对齐真实结算表 {len(outcomes):,} 行 ({time.time() - t0:.1f}s)", flush=True)

    feat = build_seat_features(seats, outcomes=outcomes, prior_weight=10.0)
    feat.to_parquet(OUT_FP, index=False)

    print(f"写入 {OUT_FP.name}: {len(feat):,} 行 x {len(SEAT_FEATURES)} 个特征 "
          f"| 总耗时 {time.time() - t0:.1f}s", flush=True)
    print("\n特征均值与非空率摘要：")
    for c in SEAT_FEATURES:
        s = feat[c]
        print(f"  {c:<22s} 非空 {s.notna().mean()*100:5.1f}% | 均值 {s.mean():+8.4f} | 标准差 {s.std():8.4f}")


if __name__ == "__main__":
    main()
