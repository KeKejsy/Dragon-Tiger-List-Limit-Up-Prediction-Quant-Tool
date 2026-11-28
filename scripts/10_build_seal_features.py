"""Step 10: 从 5 分钟线计算封板特征，并入数据集。

输出
  data/processed/seal_features.parquet   每个 (code, date) 的封板特征
  data/processed/seal_report.txt         覆盖率与分布

然后重跑 05_build_dataset.py 会自动把 s_* 特征并进 dataset_v1.parquet。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.seal import SEAL_FEATURES, build_seal_features  # noqa: E402

PROC = ROOT / "data" / "processed"
MINUTE = ROOT / "data" / "raw" / "minute"
DAILY = ROOT / "data" / "raw" / "daily"
OUT = PROC / "seal_features.parquet"
REPORT = PROC / "seal_report.txt"


def main():
    log = ["=== Step 10: 封板特征 ==="]
    files = sorted(MINUTE.glob("*.parquet"))
    log.append(f"分钟线文件 {len(files)} 个")

    parts, skipped = [], 0
    for i, fp in enumerate(files, 1):
        bs_code = fp.stem                      # 形如 sh.600814
        code = bs_code.split(".")[-1]
        dfp = DAILY / f"{code}.parquet"
        if not dfp.exists():
            skipped += 1
            continue
        try:
            minute = pd.read_parquet(fp)
            daily = pd.read_parquet(dfp)
            feat = build_seal_features(minute, daily, code)
            if not feat.empty:
                parts.append(feat)
        except Exception as e:
            skipped += 1
            if skipped <= 5:
                log.append(f"  {bs_code} 失败 {type(e).__name__}: {e}")
        if i % 500 == 0:
            log.append(f"  已处理 {i}/{len(files)}")

    if not parts:
        log.append("没有产出任何封板特征")
        print("\n".join(log))
        return

    seal = pd.concat(parts, ignore_index=True)
    seal["date"] = pd.to_datetime(seal["date"])
    log.append(f"封板特征 {len(seal):,} 行 x {len(seal.columns)} 列 | 跳过 {skipped} 只")

    # 覆盖率：和核心池的上榜日对一下
    from src.features.lhb import POOL_OTHER, classify_pool

    lhb = pd.read_parquet(ROOT / "data" / "raw" / "lhb" / "lhb_main_board.parquet")
    lhb["date"] = pd.to_datetime(lhb["上榜日"])
    core = lhb[lhb["上榜原因"].map(classify_pool) != POOL_OTHER][["代码", "date"]].drop_duplicates()
    core = core.rename(columns={"代码": "code"})
    merged = core.merge(seal[["code", "date", "s_is_zt"]], on=["code", "date"], how="left")
    cov = merged["s_is_zt"].notna().mean()
    log.append(f"核心池上榜日 {len(core):,} | 有封板特征 {int(merged['s_is_zt'].notna().sum()):,} "
               f"= {cov*100:.1f}%")

    log.append("\n封板特征分布：")
    log.append(f"  T 日收盘涨停比例      {seal['s_is_zt'].mean()*100:>5.1f}%")
    log.append(f"  竞价即涨停（代理）    {seal['s_is_auction_limit'].mean()*100:>5.1f}%")
    log.append(f"  触及涨停（含未封住）  {seal['s_touched'].mean()*100:>5.1f}%")
    zt = seal[seal["s_is_zt"] == 1]
    log.append(f"  封住时炸板次数：均值 {zt['s_n_break'].mean():.2f} 中位 {zt['s_n_break'].median():.0f} "
               f"最大 {zt['s_n_break'].max():.0f}")
    log.append(f"  首封时间（距 9:30 分钟）：中位 {zt['s_first_minute'].median():.0f} "
               f"P25 {zt['s_first_minute'].quantile(.25):.0f} P75 {zt['s_first_minute'].quantile(.75):.0f}")
    log.append(f"  封住时长占比：均值 {zt['s_seal_ratio'].mean():.2f}")
    log.append(f"  首封后成交额占比：均值 {zt['s_post_seal_amt_ratio'].mean():.3f}")
    missing_bars = (seal["s_n_bars"] != 48).mean()
    log.append(f"\n  非 48 根 bar 的比例 {missing_bars*100:.2f}%（停牌日或数据缺失，建模时按缺失处理）")

    seal.to_parquet(OUT, index=False)
    log.append(f"\n写入 {OUT}")

    text = "\n".join(log)
    print(text)
    REPORT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
