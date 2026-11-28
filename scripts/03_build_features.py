"""Step 3: 从主板龙虎榜生成特征表，并给出 baseline 预览。

当前阶段只有龙虎榜数据（日线未回填），所以只产出 f_* 特征。
标签用龙虎榜自带的「上榜后1日」做代理：>=9.5% 视为涨停。
这个代理不等于真实涨停判定（除权日、ST 5% 期会有偏差），只用于早期判断
「净买入排序是否有增量」，正式回测必须换成 src/labels/builder.py 的标签。

输出
  data/processed/features_lhb.parquet
  data/processed/feature_report.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.build import build_feature_table, feature_report  # noqa: E402

LHB = ROOT / "data" / "raw" / "lhb" / "lhb_main_board.parquet"
OUT = ROOT / "data" / "processed"
LIMIT_PROXY = 9.5


def baseline_preview(df: pd.DataFrame, top_n: int = 3,
                     rules: dict | None = None) -> pd.DataFrame:
    """每日取 Top-N，看次日涨幅代理的命中率与平均收益。

    所有排序都在「核心池」（单日涨幅榜 + 三日涨幅榜）内做，
    与实盘每天只有约 20 只候选的口径一致。
    """
    core = df[(df["in_core_pool"] == 1) & df["上榜后1日"].notna()].copy()
    core["hit"] = (core["上榜后1日"] >= LIMIT_PROXY).astype(float)

    rules = rules or {
        "B0 随机": None,
        "B1 净买入额": "f_net_buy_yi",
        "B2 净买入占成交比": "f_net_buy_ratio",
        "B3 净买入占流通市值": "f_net_buy_to_cap",
        "B4 当日涨幅": "f_pct_chg",
    }
    rows = []
    rng = np.random.default_rng(42)
    for name, col in rules.items():
        picked = []
        for _, g in core.groupby("上榜日"):
            if col is None:
                take = g.sample(n=min(top_n, len(g)), random_state=int(rng.integers(1e9)))
            else:
                take = g.nlargest(top_n, col)
            picked.append(take)
        p = pd.concat(picked)
        rows.append({
            "策略": name,
            "选中样本": len(p),
            "涨停率(代理)": round(p["hit"].mean() * 100, 2),
            "次日均涨": round(p["上榜后1日"].mean(), 2),
            "次日中位": round(p["上榜后1日"].median(), 2),
        })
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== Step 3: 特征工程 ===", flush=True)

    lhb = pd.read_parquet(LHB)
    print(f"输入 {len(lhb):,} 条", flush=True)

    feat = build_feature_table(lhb)
    print(f"输出 {len(feat):,} 行 x {len(feat.columns)} 列", flush=True)

    print("\n池子分布：")
    print(feat["pool"].value_counts().to_string())
    core_n = int(feat["in_core_pool"].sum())
    days = feat["上榜日"].nunique()
    core = feat[feat["in_core_pool"] == 1]
    n3 = int(core["f_is_3day"].sum())
    print(f"\n核心池 {core_n:,} 条，覆盖 {days} 个交易日，日均 {core_n/days:.1f} 只")
    print(f"  三日榜标记 {n3:,} 条 ({n3/core_n*100:.1f}%)"
          f" | 单日榜标记 {int(core['f_is_single'].sum()):,} 条"
          f" | 两者同时命中 {int(((core['f_is_single']==1)&(core['f_is_3day']==1)).sum()):,} 条")

    print("\n缺失率体检（前 12 项，缺失最多的）：")
    rep = feature_report(feat, top=60)
    print(rep.head(12).to_string(index=False))
    rep.to_csv(OUT / "feature_report.csv", index=False)

    print("\n=== Baseline 预览（每日 Top3，核心池内）===")
    print(baseline_preview(feat).to_string(index=False))

    # 单日榜 / 三日榜分开看：B2 的增量几乎全部来自三日榜，这个拆解决定后面怎么建模
    for pool, name in [("single", "单日榜"), ("three_day", "三日榜")]:
        sub = feat[feat["pool"] == pool]
        print(f"\n--- 仅{name}（{len(sub):,} 条）---")
        print(baseline_preview(sub, rules={"B0 随机": None, "B2 净买入占成交比": "f_net_buy_ratio"})
              .to_string(index=False))

    feat.to_parquet(OUT / "features_lhb.parquet", index=False)
    print(f"\n写入 {OUT / 'features_lhb.parquet'}")
    print(f"写入 {OUT / 'feature_report.csv'}")


if __name__ == "__main__":
    main()
