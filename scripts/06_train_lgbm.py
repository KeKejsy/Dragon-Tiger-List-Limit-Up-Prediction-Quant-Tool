"""Step 6: LightGBM 基线 + purged walk-forward 验证 + 与 B2 正面对比。

为什么不是普通交叉验证
  相邻交易日的样本高度相关（同一天 5-7 只同题材股其实是同一个观测），
  随机切分会让验证集和训练集共享同一天的截面信息，AUC 虚高。
  这里按日期切、并在训练集与测试集之间留 10 个交易日的 embargo，
  切断 T+1 标签的跨日重叠。

输出
  data/processed/lgbm_report.txt      分折指标 + 与 B2 的对比 + 特征重要性
  data/processed/lgbm_model.txt       最后一折的模型

用法
  ./.venv/Scripts/python.exe scripts/06_train_lgbm.py
  ./.venv/Scripts/python.exe scripts/06_train_lgbm.py --label y_limit_tradable
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.build import available_features  # noqa: E402

PROC = ROOT / "data" / "processed"
DATA = PROC / "dataset_v1.parquet"
OUT_REPORT = PROC / "lgbm_report.txt"
OUT_MODEL = PROC / "lgbm_model.txt"

FOLDS = [                      # (训练截止, 测试起, 测试止)
    ("2022-12-31", "2023-01-01", "2023-12-31"),
    ("2023-12-31", "2024-01-01", "2024-12-31"),
    ("2024-12-31", "2025-01-01", "2025-12-31"),
    ("2025-12-31", "2026-01-01", "2026-12-31"),
]
EMBARGO = 10                   # 训练/测试之间的交易日空档
TOP_N = 3
WEIGHT_3DAY = 0.4

PARAMS = dict(
    objective="binary",
    metric="auc",
    learning_rate=0.03,
    num_leaves=15,             # 样本量不大，叶子数压小一点防过拟合
    min_data_in_leaf=40,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=5.0,
    verbose=-1,
    seed=42,
)


def topk_metrics(df: pd.DataFrame, score_col: str, label: str, top_n: int = TOP_N) -> dict:
    """每日取分数最高的 top_n，统计命中率与次日收益。"""
    picks = [g.nlargest(top_n, score_col) for _, g in df.groupby("上榜日") if len(g)]
    p = pd.concat(picks) if picks else df.iloc[:0]
    if p.empty:
        return {"样本": 0, "命中率": np.nan, "次日均涨": np.nan}
    return {
        "样本": len(p),
        "命中率": round(float(p[label].mean()) * 100, 2),
        "次日均涨": round(float(p["ret_t1"].mean()), 2),
    }


def run_fold(df: pd.DataFrame, feats: list[str], label: str,
             train_end: str, test_start: str, test_end: str, log: list[str]):
    dates = np.sort(df["上榜日"].unique())
    train_end_ts = np.datetime64(train_end)
    test_start_ts = np.datetime64(test_start)
    test_end_ts = np.datetime64(test_end)

    # embargo：训练集里最后 10 个交易日要挖掉
    before = dates[dates <= train_end_ts]
    cutoff = before[-EMBARGO] if len(before) > EMBARGO else train_end_ts

    tr = df[(df["上榜日"] <= cutoff) & df[label].notna()]
    te = df[(df["上榜日"] >= test_start_ts) & (df["上榜日"] <= test_end_ts) & df[label].notna()]
    if len(tr) < 500 or len(te) < 50:
        log.append(f"  跳过 {test_start[:4]}：训练 {len(tr)} / 测试 {len(te)} 样本不足")
        return None

    w = np.where(tr["f_is_3day"] == 1, WEIGHT_3DAY, 1.0) * \
        (tr[label].eq(0).sum() / max(tr[label].eq(1).sum(), 1)) ** 0.5   # 轻量类别平衡
    dtr = lgb.Dataset(tr[feats], label=tr[label], weight=w)
    model = lgb.train(PARAMS, dtr, num_boost_round=400)

    te = te.copy()
    te["score"] = model.predict(te[feats])
    auc = roc_auc_score(te[label], te["score"])

    mine = topk_metrics(te, "score", label)
    b2 = topk_metrics(te.assign(_b2=te["f_net_buy_ratio"]), "_b2", label)
    b0 = topk_metrics(te.assign(_r=np.random.default_rng(0).random(len(te))), "_r", label)

    log.append(f"  {test_start[:4]}: 训练 {len(tr):,} / 测试 {len(te):,} | AUC {auc:.4f}")
    log.append(f"    模型 Top3  命中率 {mine['命中率']:>5.2f}%  次日均涨 {mine['次日均涨']:>5.2f}%")
    log.append(f"    B2   Top3  命中率 {b2['命中率']:>5.2f}%  次日均涨 {b2['次日均涨']:>5.2f}%"
               f"   (增量 {mine['命中率']-b2['命中率']:+.2f}pp)")
    log.append(f"    B0   Top3  命中率 {b0['命中率']:>5.2f}%  次日均涨 {b0['次日均涨']:>5.2f}%")
    return dict(year=test_start[:4], auc=auc, mine=mine, b2=b2, b0=b0,
                model=model, n_train=len(tr), n_test=len(te))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="y_limit")
    args = ap.parse_args()

    log = [f"=== Step 6: LightGBM ({args.label}) ==="]
    df = pd.read_parquet(DATA)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    df = df[df[args.label].notna()].sort_values("上榜日").reset_index(drop=True)

    feats = [c for c in available_features(df) if c not in (args.label, "ret_t1")]
    log.append(f"样本 {len(df):,} | 日期 {df['上榜日'].min().date()} ~ {df['上榜日'].max().date()}")
    log.append(f"正样本率 {df[args.label].mean()*100:.2f}% | 特征 {len(feats)} 个")
    log.append(f"purged walk-forward，embargo {EMBARGO} 个交易日，三日榜权重 {WEIGHT_3DAY}\n")

    results, last = [], None
    for tr_end, te_s, te_e in FOLDS:
        r = run_fold(df, feats, args.label, tr_end, te_s, te_e, log)
        if r:
            results.append(r)
            last = r

    if results:
        log.append("\n--- 汇总 ---")
        log.append(f"  平均 AUC          {np.mean([r['auc'] for r in results]):.4f}")
        log.append(f"  模型 Top3 平均命中 {np.mean([r['mine']['命中率'] for r in results]):.2f}%")
        log.append(f"  B2   Top3 平均命中 {np.mean([r['b2']['命中率'] for r in results]):.2f}%")
        delta = np.mean([r["mine"]["命中率"] - r["b2"]["命中率"] for r in results])
        verdict = "跑赢 B2，有增量" if delta > 2 else ("略胜，需再看收益" if delta > 0 else "打不过 B2，回去改因子")
        log.append(f"  相对 B2 增量      {delta:+.2f}pp  → {verdict}")
        log.append(f"  模型 Top3 平均次日收益 {np.mean([r['mine']['次日均涨'] for r in results]):.2f}%"
                   f" | B2 {np.mean([r['b2']['次日均涨'] for r in results]):.2f}%")

        imp = pd.Series(last["model"].feature_importance("gain"), index=feats).sort_values(ascending=False)
        log.append("\n--- 特征重要性 Top 15（最后一折，gain）---")
        for k, v in imp.head(15).items():
            log.append(f"  {k:<24} {v:>12,.0f}")
        last["model"].save_model(str(OUT_MODEL))

    text = "\n".join(log)
    print(text)
    OUT_REPORT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
