"""14:40 时点模型：预测「次日开盘大涨」的概率。

与之前所有脚本的区别
    样本池 = 14:40 未封板、涨幅 >= 3%、流动性达标
    特征   = 只有 14:40 之前可得的 17 个（见 ds1440.parquet / FEATURES）
    标签   = to_open >= 2%（次日开盘大涨），以及收益回归

评估的重点不是 AUC，而是「每日按概率取 Top-K 的隔夜收益」——
用户要的是能下单的名单，不是一个分数。

已知局限（必须写在结论里）
    回测池只有「最终上了龙虎榜」的票（分钟线只回填了这批）。
    全市场验证显示缩量信号在未上榜股票里同样有效（+1.13%），
    那批票才是实盘的主力，所以实盘频次会明显高于这里的日均笔数。
"""
import os
import sys

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.advice.two_stage import ROUND_TRIP_COST  # noqa: E402

DATA = "data/processed/ds1440.parquet"
OUT = "data/processed/pred1440.parquet"
REPORT = Path("data/processed/report1440.txt")

FEATURES = [
    "x_pct_1440", "x_dist_limit", "x_amt_1440_yi", "x_amt_ratio", "x_turn_1440",
    "x_log_cap", "x_log_price", "x_streak_prev", "x_pct_prev", "x_pct_5d",
    "x_ma5_dev", "x_lhb_5d", "x_lhb_1d", "x_lhb_20d", "x_zt_prev",
    "x_mkt_pct", "x_mkt_zt",
]

FOLDS = [
    ("2022-12-31", "2023-01-01", "2023-12-31"),
    ("2023-12-31", "2024-01-01", "2024-12-31"),
    ("2024-12-31", "2025-01-01", "2025-12-31"),
    ("2025-12-31", "2026-01-01", "2026-12-31"),
]
EMBARGO = 10

REG = dict(objective="regression", metric="rmse", learning_rate=0.04,
           num_leaves=15, min_data_in_leaf=80, feature_fraction=0.75,
           bagging_fraction=0.8, bagging_freq=5, lambda_l2=5.0,
           verbose=-1, num_threads=4)
CLS = dict(objective="binary", metric="auc", learning_rate=0.04,
           num_leaves=15, min_data_in_leaf=80, feature_fraction=0.75,
           bagging_fraction=0.8, bagging_freq=5, lambda_l2=5.0,
           verbose=-1, num_threads=4)


def build_pool(df: pd.DataFrame) -> pd.DataFrame:
    """候选池：14:40 未封板 + 涨幅>=3% + 剔除 5% 整数关口 + 流动性下限。"""
    b = df[(df["seal_1440"] == 0) & (df["pct_1440"] >= 3)].copy()
    b = b[~b["pct_1440"].between(4.75, 5.25)]
    b = b[b["amt_1440_yi"] >= 0.5]
    b["y_open2"] = (b["to_open"] >= 2).astype(float)
    b["y_open3"] = (b["to_open"] >= 3).astype(float)
    return b.sort_values("date").reset_index(drop=True)


def walk_forward(df: pd.DataFrame, log: list) -> pd.DataFrame:
    parts = []
    for tr_end, te_s, te_e in FOLDS:
        dates = np.sort(df["date"].unique())
        before = dates[dates <= tr_end]
        cutoff = before[-EMBARGO] if len(before) > EMBARGO else tr_end
        tr = df[df["date"] <= cutoff].dropna(subset=["to_open"])
        te = df[(df["date"] >= te_s) & (df["date"] <= te_e)].dropna(subset=["to_open"])
        if len(tr) < 500 or len(te) < 40:
            continue
        te = te.copy()
        # 回归目标：隔夜收益
        m_reg = lgb.train(REG, lgb.Dataset(tr[FEATURES], label=tr["to_open"]), num_boost_round=400)
        te["pred_reg"] = m_reg.predict(te[FEATURES])
        # 分类目标：隔夜 >= 2%
        m_cls = lgb.train(CLS, lgb.Dataset(tr[FEATURES], label=tr["y_open2"]), num_boost_round=300)
        te["pred_cls"] = m_cls.predict(te[FEATURES])

        ic = spearmanr(te["pred_reg"], te["to_open"]).statistic
        auc = roc_auc_score(te["y_open2"], te["pred_cls"]) if te["y_open2"].nunique() > 1 else np.nan
        log.append(f"  {te_s[:4]}: 训练 {len(tr):>5} 测试 {len(te):>4} | "
                   f"RankIC {ic:+.4f} | AUC {auc:.4f} | 基础率 {te['y_open2'].mean()*100:.1f}%")
        parts.append(te)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def perf(picks: pd.DataFrame, name: str, n_days: int, cost: float) -> dict:
    if picks.empty:
        return {}
    r = picks["to_open"].dropna()
    return {
        "策略": name,
        "笔数": len(picks),
        "日均": round(len(picks) / n_days, 2),
        "毛收益": round(r.mean(), 2),
        "净收益": round(r.mean() - cost, 2),
        "中位": round(r.median(), 2),
        "胜率": round((r > 0).mean() * 100, 1),
        "大涨率>=2": round((r >= 2).mean() * 100, 1),
        "到T1收盘": round(picks["to_t1close"].mean(), 2),
    }


def main():
    log = ["=== 14:40 时点模型：预测次日开盘大涨 ==="]
    df = pd.read_parquet(DATA)
    df["date"] = df["date"].astype(str)
    pool = build_pool(df)
    n_days = pool["date"].nunique()
    log.append(f"候选池 {len(pool):,} 条 / {n_days} 个交易日 / 日均 {len(pool)/n_days:.2f}")
    log.append(f"基础率：隔夜>=2% {pool['y_open2'].mean()*100:.1f}% | "
               f"隔夜均值 {pool['to_open'].mean():+.2f}% | 中位 {pool['to_open'].median():+.2f}%")

    total = pool["to_open"].notna().sum()
    log.append(f"特征 {len(FEATURES)} 个 | 有标签样本 {total:,}")

    log.append("\n--- 滚动验证（每年一折，留 10 日 embargo）---")
    oos = walk_forward(pool, log)
    if oos.empty:
        print("\n".join(log))
        return

    test_days = oos["date"].nunique()
    log.append(f"\n样本外 {len(oos):,} 条 / {test_days} 个交易日")

    cost = ROUND_TRIP_COST
    rows = []
    rows.append(perf(oos, "全买（不做筛选）", test_days, cost))

    # 规则基线：缩量 + 涨幅 + 前期涨幅
    rule = oos[(oos["x_amt_ratio"] < 1.0) & (oos["pct_1440"].between(4, 7)) & (oos["x_pct_5d"] < 10)]
    rows.append(perf(rule, "规则：缩量<1.0 且 涨幅4~7 且 5日<10%", test_days, cost))

    # 模型 Top-K
    for k in (1, 2, 3, 5):
        top = oos.sort_values("pred_cls", ascending=False).groupby("date").head(k)
        rows.append(perf(top, f"模型概率 Top{k}", test_days, cost))
    for k in (1, 3):
        top = oos.sort_values("pred_reg", ascending=False).groupby("date").head(k)
        rows.append(perf(top, f"模型回归 Top{k}", test_days, cost))

    # 模型 + 缩量过滤（两道）
    both = oos[oos["x_amt_ratio"] < 1.2]
    for k in (1, 2, 3):
        top = both.sort_values("pred_cls", ascending=False).groupby("date").head(k)
        rows.append(perf(top, f"缩量<1.2 后再取模型 Top{k}", test_days, cost))

    table = pd.DataFrame([r for r in rows if r])
    log.append("\n=== 隔夜收益对比（14:40 买入 → T+1 开盘卖，已扣 0.35%）===")
    log.append(table.to_string(index=False))

    # 模型分年
    log.append("\n=== 模型概率 Top3 分年 ===")
    t3 = oos.sort_values("pred_cls", ascending=False).groupby("date").head(3).copy()
    t3["y"] = t3["date"].str[:4]
    yr = t3.groupby("y").agg(笔数=("to_open", "size"), 毛=("to_open", "mean"),
                             中位=("to_open", "median"),
                             胜率=("to_open", lambda s: (s > 0).mean() * 100),
                             大涨率=("y_open2", lambda s: s.mean() * 100),
                             到T1收盘=("to_t1close", "mean")).round(2)
    log.append(yr.to_string())

    # 特征重要性
    m = lgb.train(CLS, lgb.Dataset(pool.dropna(subset=["to_open"])[FEATURES],
                                   label=pool.dropna(subset=["to_open"])["y_open2"]),
                  num_boost_round=300)
    imp = pd.Series(m.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    log.append("\n特征重要性 Top 8（gain）：")
    for k, v in imp.head(8).items():
        log.append(f"  {k:<18} {v:>10.0f}")

    oos.to_parquet(OUT, index=False)
    log.append(f"\n写入 {OUT}")
    REPORT.write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
