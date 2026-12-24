"""Step 10c: 离线构建板块梯队共振、动态题材相关性共振，以及 T+1 09:25 实时板块竞价快照。

输入（100% 本地现成数据，零网络请求）：
    data/raw/lhb/lhb_main_board.parquet
    data/raw/daily/{code}.parquet           (3,250 只)
    data/meta/stock_sector_map.parquet      (官方行业映射，100% 覆盖)

输出：
    data/processed/sector_features.parquet   (代码, 上榜日) -> 15 个 T 日 sec_*/peer_* 特征
    data/processed/sector_t1_auction.parquet (代码, 上榜日) -> 7 个 T+1 09:25 实时全市场/行业/同行竞价特征
                                                              （仅允许用于 09:25 二阶段重打分，严禁进 T 日模型！）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config.regime import is_main_board  # noqa: E402
from src.features.sector import (  # noqa: E402
    PEER_CORR_FEATURES,
    SECTOR_FEATURES,
    SECTOR_STATIC_FEATURES,
    T1_SECTOR_AUCTION_FEATURES,
    build_industry_features,
    build_peer_corr_and_t1_auction,
)
from src.labels.limit_price import TOL  # noqa: E402

RAW_LHB = ROOT / "data/raw/lhb/lhb_main_board.parquet"
RAW_DAILY = ROOT / "data/raw/daily"
SECTOR_MAP = ROOT / "data/meta/stock_sector_map.parquet"
PROC = ROOT / "data/processed"


def _lu(pre: np.ndarray, r: float = 0.10) -> np.ndarray:
    return np.floor(pre * (1.0 + r) * 100.0 + 0.5 + 1e-8) / 100.0


def _ld(pre: np.ndarray, r: float = 0.10) -> np.ndarray:
    return np.floor(pre * (1.0 - r) * 100.0 + 0.5 + 1e-8) / 100.0


def extract_stock_panel_with_t1(daily: pd.DataFrame, code: str) -> pd.DataFrame:
    """提取全主板逐日原子面板（含 T 日状态与严格分离的 T+1 09:25 竞价跳空）。"""
    if not is_main_board(code) or daily is None or daily.empty:
        return pd.DataFrame()
    d = daily[["date", "open", "high", "low", "close", "preclose"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "preclose"):
        d[col] = pd.to_numeric(d[col], errors="coerce")

    o = d["open"].to_numpy(float)
    h = d["high"].to_numpy(float)
    c = d["close"].to_numpy(float)
    pre = d["preclose"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = c / pre - 1.0
        gap = o / pre - 1.0
        exdiv = (np.abs(ret) > 0.12) | (np.abs(gap) > 0.12) | (~np.isfinite(ret)) | (pre <= 0)

    lp, ldp = _lu(pre, 0.10), _ld(pre, 0.10)
    is_zt = (~exdiv) & (c >= lp - TOL)
    is_dt = (~exdiv) & (c <= ldp + TOL)
    is_broke = (~exdiv) & (h >= lp - TOL) & (~is_zt)

    zt_int = is_zt.astype(np.int32)
    s_zt = pd.Series(zt_int)
    streak = s_zt.groupby((s_zt == 0).cumsum()).cumsum().to_numpy(np.int32)

    gap_days = d["date"].diff().dt.days.fillna(999).to_numpy()
    prev_zt = np.concatenate(([False], is_zt[:-1])) & (gap_days <= 10) & (~exdiv)

    # T+1 09:25 集合竞价信息（只用于 09:25 实时快照，绝不进入 T 日特征计算！）
    d1 = d["date"].shift(-1)
    o1 = d["open"].shift(-1).to_numpy(float)
    pc1 = d["preclose"].shift(-1).to_numpy(float)
    lp1, ld1 = _lu(pc1, 0.10), _ld(pc1, 0.10)
    next_days = (d1 - d["date"]).dt.days.fillna(999).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        ngap = (o1 / pc1 - 1.0) * 100.0
        ok_n = (next_days <= 10) & np.isfinite(ngap) & (np.abs(ngap) <= 12.0) & (pc1 > 0)
    next_gap = np.where(ok_n, ngap, np.nan)
    next_open_zt = (ok_n & (o1 >= lp1 - TOL)).astype(np.int8)
    next_open_dt = (ok_n & (o1 <= ld1 + TOL)).astype(np.int8)

    out = pd.DataFrame({
        "code": code,
        "date": d["date"],
        "ret": np.where(~exdiv, ret, np.nan),
        "is_zt": zt_int.astype(np.int8),
        "is_dt": is_dt.astype(np.int8),
        "is_broke": is_broke.astype(np.int8),
        "streak": streak,
        "prev_zt": prev_zt.astype(np.int8),
        "next_gap": next_gap,
        "next_open_zt": next_open_zt,
        "next_open_dt": next_open_dt,
    })
    return out[~exdiv].reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    print("=== Step 10c: 构建板块共振 + 60日动态题材同行 + T+1 09:25 板块竞价快照 ===", flush=True)
    if not SECTOR_MAP.exists():
        raise FileNotFoundError(f"缺少 {SECTOR_MAP}，请先运行 scripts/01c_fetch_sector_map.py")

    smap = pd.read_parquet(SECTOR_MAP)
    lhb = pd.read_parquet(RAW_LHB, columns=["代码", "上榜日"]).drop_duplicates()
    lhb["代码"] = lhb["代码"].astype(str).str.zfill(6)
    lhb["上榜日"] = pd.to_datetime(lhb["上榜日"])
    print(f"目标龙虎榜样本 {len(lhb):,} 条，行业表 {len(smap):,} 只股票", flush=True)

    parts = []
    daily_files = sorted(RAW_DAILY.glob("*.parquet"))
    for i, fp in enumerate(daily_files, 1):
        code = fp.stem
        try:
            d = pd.read_parquet(fp, columns=["date", "open", "high", "low", "close", "preclose"])
            sub = extract_stock_panel_with_t1(d, code)
            if not sub.empty:
                parts.append(sub)
        except Exception:
            continue
        if i % 800 == 0 or i == len(daily_files):
            print(f"  [daily] {i}/{len(daily_files)} ({time.time() - t0:.1f}s)", flush=True)

    panel = pd.concat(parts, ignore_index=True)
    print(f"全主板逐日面板 {len(panel):,} 行 ({time.time() - t0:.1f}s)", flush=True)

    sec_df = build_industry_features(panel, smap, target_keys=lhb)
    print(f"留一法行业共振特征完成 ({time.time() - t0:.1f}s)", flush=True)

    peer_df, t1_df = build_peer_corr_and_t1_auction(panel, smap, target_keys=lhb)
    print(f"60日相关性动态题材与 09:25 板块竞价完成 ({time.time() - t0:.1f}s)", flush=True)

    all_sec = sec_df.merge(peer_df, on=["代码", "上榜日"], how="left")
    sec_out = PROC / "sector_features.parquet"
    t1_out = PROC / "sector_t1_auction.parquet"
    all_sec.to_parquet(sec_out, index=False)
    t1_df.to_parquet(t1_out, index=False)

    print(f"\n写入 {sec_out.name}: {len(all_sec):,} 行 x {len(SECTOR_FEATURES)} 个 T 日特征")
    for c in SECTOR_FEATURES:
        s = all_sec[c]
        print(f"  {c:<20s} 非空 {s.notna().mean()*100:5.1f}% | 均值 {s.mean():+8.4f}")

    print(f"\n写入 {t1_out.name}: {len(t1_df):,} 行 x {len(T1_SECTOR_AUCTION_FEATURES)} 个 09:25 竞价特征 | 总耗时 {time.time() - t0:.1f}s")
    for c in T1_SECTOR_AUCTION_FEATURES:
        s = t1_df[c]
        print(f"  {c:<20s} 非空 {s.notna().mean()*100:5.1f}% | 均值 {s.mean():+8.4f}")


if __name__ == "__main__":
    main()
