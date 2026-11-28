"""14:40 时点：预测「今日收盘会不会封板」（= 会不会进龙虎榜）。

这是双时点里 14:40 那一半的任务。
它不预测明日收益，只预测「今天这票会不会被封在涨停」——
因为封板是进龙虎榜的充分条件，也是明日溢价的来源。

已知局限：训练样本全是「最终上了榜」的票（分钟线只回填了这批），
所以模型没见过「14:40 涨 5% 但收盘掉下来且没上榜」的样本，
实盘全市场扫描时会有偏差。这里只做能力验证，不做最终交付。
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FEATS = [
    "x_pct_1440", "x_dist_limit", "x_amt_1440_yi", "x_amt_ratio", "x_turn_1440",
    "x_log_cap", "x_log_price", "x_streak_prev", "x_pct_prev", "x_pct_5d",
    "x_ma5_dev", "x_lhb_5d", "x_lhb_1d", "x_lhb_20d", "x_zt_prev",
    "x_mkt_pct", "x_mkt_zt", "seal_1440",
]
FOLDS = [
    ("2022-12-31", "2023-01-01", "2023-12-31"),
    ("2023-12-31", "2024-01-01", "2024-12-31"),
    ("2024-12-31", "2025-01-01", "2025-12-31"),
    ("2025-12-31", "2026-01-01", "2026-12-31"),
]
P = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=31,
         min_data_in_leaf=60, feature_fraction=0.8, bagging_fraction=0.8,
         bagging_freq=5, lambda_l2=3.0, verbose=-1, num_threads=4)


def main():
    d = pd.read_parquet("data/processed/ds1440.parquet")
    v = pd.read_parquet("data/processed/dataset_v1.parquet")
    v["date"] = pd.to_datetime(v["上榜日"]).dt.strftime("%Y-%m-%d")
    # 注意标签：本脚本预测的是「T 日收盘封板」，用 s_is_zt；
    # y_limit 是 T+1 收盘涨停，是完全不同的东西，只能用来观察后续收益。
    m = d.merge(v[["代码", "date", "y_limit", "ret_t1", "gap", "s_is_zt"]],
                left_on=["code", "date"], right_on=["代码", "date"], how="inner")
    m["today_zt"] = m["s_is_zt"].fillna(0).astype(int)
    print(f"可训练样本 {len(m):,} | T 日收盘封板率 {m.today_zt.mean()*100:.1f}%")

    b = m[m["pct_1440"] >= 3].copy()
    print(f"14:40 涨幅>=3% 的样本 {len(b):,} | T 日收盘封板率 {b.today_zt.mean()*100:.1f}%")
    print(f"  其中 14:40 已封板 {int(b.seal_1440.sum()):,} → 收盘仍封板 "
          f"{b[b.seal_1440==1].today_zt.mean()*100:.1f}%")
    print(f"  其中 14:40 未封板 {int((b.seal_1440==0).sum()):,} → 收盘封板 "
          f"{b[b.seal_1440==0].today_zt.mean()*100:.1f}%")

    feats = [c for c in FEATS if c in b.columns]
    parts = []
    print("\n--- 滚动验证 ---")
    for tr_end, te_s, te_e in FOLDS:
        dates = np.sort(b["date"].unique())
        before = dates[dates <= tr_end]
        cut = before[-10] if len(before) > 10 else tr_end
        tr = b[b["date"] <= cut]
        te = b[(b["date"] >= te_s) & (b["date"] <= te_e)].copy()
        if len(tr) < 500 or len(te) < 50:
            continue
        mdl = lgb.train(P, lgb.Dataset(tr[feats], label=tr["today_zt"]), num_boost_round=350)
        te["p_zt"] = mdl.predict(te[feats])
        auc = roc_auc_score(te["today_zt"], te["p_zt"]) if te["today_zt"].nunique() > 1 else np.nan
        print(f"  {te_s[:4]}: 训练 {len(tr):>5} 测试 {len(te):>4} | AUC {auc:.4f}")
        parts.append(te)

    if not parts:
        return
    o = pd.concat(parts, ignore_index=True)
    print(f"\n=== 样本外 Top-K（按 P(今日收盘封板) 排序，{len(o):,} 条）===")
    for k in (1, 3, 5, 10):
        t = o.sort_values("p_zt", ascending=False).groupby("date").head(k)
        print(f"  Top{k:<3} {len(t):>5} 条 | 今日封板率 {t.today_zt.mean()*100:>5.1f}% "
              f"| T+1 涨停率 {t.y_limit.mean()*100:>5.1f}% | T+1 均涨 {t.ret_t1.mean():>+6.2f}%")
    print(f"  全池  {len(o):>5} 条 | 今日封板率 {o.today_zt.mean()*100:>5.1f}% "
          f"| T+1 均涨 {o.ret_t1.mean():>+6.2f}%")

    # 关键：14:40 未封板的票，模型能不能挑出「尾盘会封板」的
    print("\n=== 14:40 未封板中，模型挑「尾盘会封板」的能力 ===")
    u = o[o.seal_1440 == 0]
    print(f"  未封板样本 {len(u):,} | 其中尾盘封板 {int(u.today_zt.sum()):,} = {u.today_zt.mean()*100:.1f}%")
    for k in (1, 3):
        t = u.sort_values("p_zt", ascending=False).groupby("date").head(k)
        print(f"  Top{k}: {len(t)} 条 | 实际封板率 {t.today_zt.mean()*100:.1f}% "
              f"（提升 {(t.today_zt.mean()-u.today_zt.mean())*100:+.1f}pp）| T+1 均涨 {t.ret_t1.mean():+.2f}%")

    imp = pd.Series(mdl.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("\n特征重要性 Top 6：")
    for k_, v_ in imp.head(6).items():
        print(f"  {k_:<16} {v_:>9.0f}")


if __name__ == "__main__":
    main()
