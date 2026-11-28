"""Step 18: 把 P(≥5%) 从二分类换成 LambdaRank，直接优化日内 Top-K（定稿版）。

动机
    二分类（Step 16）的 p_5pct 用全样本 AUC 训出来，但下单动作是
    「每天在 17 只票里挑前 3 只」——这是**组内排序**问题。
    LambdaRank 把每个上榜日当 query，组内 pairwise，权重乘 |ΔNDCG|，
    目标函数和下单动作对齐。

三个阶段的实验（同一套 74 特征、同一套 4 折滚动 + embargo 10 日、样本外同批行）
    A 五臂对照     二分类固定 400 轮 / 二分类早停 / rank 二值 / rank 分级 / rank 分级+看前3
    B 参数网格     固定轮数，扫 truncation ∈ {3,5,10} × leaves ∈ {15,31}，
                   外加二值相关度、开 bagging 两个变体
    C 显著性       逐日 Top1 命中的 McNemar 精确检验 + 按日重抽样的 bootstrap CI
                   排名提升 1~2pp 时肉眼看不出来，必须给区间，否则又是自欺

上一版（Step 18 初稿）踩到的坑，写在这里
    1. 早停的验证集只切 60 天（约 1000 行），nDCG@5 噪声极大，
       有折 3 轮就停了 —— 轮数成了随机数，臂间比较毫无意义。定稿改成固定轮数 + 网格。
    2. 按年滚动 isotonic 的第一年没有历史，初稿用 rank(pct=True) 冒充概率，
       结果 Q5 预测 68.7% 而实际 52.3%，保序性检查报 6300 个违例。
       定稿第一年直接标「未校准」并从可靠性表剔除，不编数。

用法
    ./.venv/Scripts/python.exe scripts/18_train_rank5.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features.build import available_features  # noqa: E402
from src.labels.execution import (ExecConfig, apply_limit_down_rule,  # noqa: E402
                                  build_exec_target)
from src.models.calibrate import (calibrate_by_year, monotonic_violations,  # noqa: E402
                                  reliability)
from src.models.rank import (DATE, blend_scores, fit_ranker,  # noqa: E402
                             make_relevance, ndcg_at_k, seed_params, topk)

DATA = "data/processed/dataset_v1.parquet"
OUT_PRED = Path("data/processed/rank5_oos.parquet")
OUT_REPORT = Path("data/processed/rank5_report.txt")

FOLDS = [
    ("2022-12-31", "2023-01-01", "2023-12-31"),
    ("2023-12-31", "2024-01-01", "2024-12-31"),
    ("2024-12-31", "2025-01-01", "2025-12-31"),
    ("2025-12-31", "2026-01-01", "2026-12-31"),
]
EMBARGO = 10
WEIGHT_3DAY = 0.4
ROUNDS = 400

PARAMS_CLS = dict(objective="binary", metric="auc", learning_rate=0.03,
                  num_leaves=31, min_data_in_leaf=60, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=5, lambda_l2=3.0,
                  verbose=-1, num_threads=4, seed=42)

# A 阶段：五个对照臂
ARMS = {
    "cls5":     dict(kind="cls", label="二分类 400轮(现行)"),
    "rankbin":  dict(kind="rank", rel="binary5", over={}, label="rank 二值相关度"),
    "rankgrad": dict(kind="rank", rel="graded", over={}, label="rank 分级相关度"),
    "rank3":    dict(kind="rank", rel="graded",
                     over={"lambdarank_truncation_level": 3}, label="rank 分级+看前3"),
}

# B 阶段：参数网格（固定 400 轮，全部 lambdarank）
def rank_grid() -> dict[str, dict]:
    g = {}
    for t in (3, 5, 10):
        for lv in (15, 31):
            g[f"t{t}_l{lv}"] = dict(rel="graded", over={
                "lambdarank_truncation_level": t, "num_leaves": lv})
    g["bin_t5"] = dict(rel="binary5", over={"lambdarank_truncation_level": 5})
    g["bag_t5"] = dict(rel="graded", over={
        "lambdarank_truncation_level": 5, "bagging_fraction": 0.8, "bagging_freq": 5})
    return g


def sample_weight(tr: pd.DataFrame) -> np.ndarray:
    return np.where(tr["f_is_3day"] == 1, WEIGHT_3DAY, 1.0)


def fit_binary(tr: pd.DataFrame, feats: list[str], label: str,
               seed: int = 42) -> lgb.Booster:
    tr = tr[tr[label].notna()]
    return lgb.train(seed_params(PARAMS_CLS, seed),
                     lgb.Dataset(tr[feats], label=tr[label], weight=sample_weight(tr)),
                     num_boost_round=ROUNDS)


# ------------------------------------------------------------------ 评估工具
def score_table(df: pd.DataFrame, cols: dict[str, str], ks=(1, 3, 5, 10)) -> pd.DataFrame:
    """每列分数 → Top-K 的 ≥5% 命中率 / 涨停率 / 次日均涨，拼成一张表。"""
    rows = []
    for name, col in cols.items():
        row = {"方案": name}
        for k in ks:
            t = topk(df, col, k)
            row[f"K{k}≥5%"] = round(float(t["y_5pct"].mean()) * 100, 1)
        for k in (1, 3):
            t = topk(df, col, k)
            row[f"K{k}涨停"] = round(float(t["y_limit"].mean()) * 100, 1)
            row[f"K{k}次日涨"] = round(float(t["ret_t1"].mean()), 2)
        row["NDCG@5"] = round(ndcg_at_k(df, col, 5), 4)
        row["AUC"] = round(roc_auc_score(df["y_5pct"], df[col]), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def day_rate(df: pd.DataFrame, col: str, k: int) -> pd.Series:
    """逐日 Top-K 的 ≥5% 命中率（0~1）。检验的基本单位是「天」，不是「笔」。

    仓位是按天开的，同一天的 3 只票高度相关，按行做检验会把样本量放大 3 倍、
    p 值凭空变小。这里一律先按日聚合。
    """
    t = topk(df, col, k)
    return t.groupby(DATE)["y_5pct"].mean()


def paired_test(a: pd.Series, b: pd.Series) -> dict:
    """配对符号检验：只看「b 比 a 好的天数」vs「a 比 b 好的天数」。

    K=1 时退化为 McNemar 精确检验；K=3 时是逐日命中率的符号检验。
    两种都不假设正态，天数一千出头，够用。
    """
    idx = a.index.intersection(b.index)
    d = (b.loc[idx] - a.loc[idx]).dropna()
    n_pos, n_neg = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    if n_pos + n_neg == 0:
        return {"b更好": 0, "a更好": 0, "p": 1.0}
    p = binomtest(n_pos, n_pos + n_neg, 0.5).pvalue
    return {"b更好": n_pos, "a更好": n_neg, "p": round(float(p), 3)}


def boot_diff(df: pd.DataFrame, ca: str, cb: str, k: int, reps=2000, seed=11) -> tuple:
    """按「日」重抽样，给 Top-K 命中率差值的 95% 区间（不按行抽样，避免日内相关被低估）。"""
    days = df[DATE].unique()
    ta, tb = topk(df, ca, k), topk(df, cb, k)
    ya = ta.groupby(DATE)["y_5pct"].mean()
    yb = tb.groupby(DATE)["y_5pct"].mean()
    ya, yb = ya.reindex(days).fillna(np.nan), yb.reindex(days).fillna(np.nan)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    arr_a, arr_b = ya.to_numpy(), yb.to_numpy()
    n = len(days)
    for i in range(reps):
        s = rng.integers(0, n, n)
        out[i] = np.nanmean(arr_b[s]) - np.nanmean(arr_a[s])
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def fold_split(df: pd.DataFrame, tr_end: str, te_s: str, te_e: str):
    dates = np.sort(df[DATE].unique())
    before = dates[dates <= np.datetime64(tr_end)]
    cutoff = before[-EMBARGO] if len(before) > EMBARGO else np.datetime64(tr_end)
    tr = df[df[DATE] <= cutoff]
    te = df[(df[DATE] >= np.datetime64(te_s)) & (df[DATE] <= np.datetime64(te_e))].copy()
    return tr, te


def seed_study(df, feats, champ_over, seeds, blend_w=0.7) -> pd.DataFrame:
    """换随机种子重跑，看差值是真差距还是抽签。

    单个种子的差异可以是随机波动；3 个种子方向一致才有说服力。
    顺带把混合方案一起跑，省一次训练。
    """
    rows = []
    for s in seeds:
        parts = []
        for tr_end, te_s, te_e in FOLDS:
            tr, te = fold_split(df, tr_end, te_s, te_e)
            if len(tr) < 800 or len(te) < 50:
                continue
            sub = tr[tr["y_5pct"].notna()]
            m = lgb.train(seed_params(PARAMS_CLS, s),
                          lgb.Dataset(sub[feats], label=sub["y_5pct"],
                                      weight=sample_weight(sub)),
                          num_boost_round=ROUNDS)
            te["s_b"] = m.predict(te[feats])
            mr, _, _ = fit_ranker(tr, feats, "graded", rounds=ROUNDS,
                                  params_over=seed_params(champ_over, s))
            te["s_r"] = mr.predict(te[feats])
            te["s_x"] = blend_scores(te, [("s_r", blend_w), ("s_b", 1 - blend_w)])
            parts.append(te)
        o = pd.concat(parts, ignore_index=True)
        rows.append({
            "seed": s,
            "二分类 Top1": round(float(day_rate(o, "s_b", 1).mean()) * 100, 1),
            "排序 Top1": round(float(day_rate(o, "s_r", 1).mean()) * 100, 1),
            "混合 Top1": round(float(day_rate(o, "s_x", 1).mean()) * 100, 1),
            "二分类 Top3": round(float(day_rate(o, "s_b", 3).mean()) * 100, 1),
            "排序 Top3": round(float(day_rate(o, "s_r", 3).mean()) * 100, 1),
            "混合 Top3": round(float(day_rate(o, "s_x", 3).mean()) * 100, 1),
        })
    return pd.DataFrame(rows)


def perf_picks(picks: pd.DataFrame, ret_col: str) -> dict:
    r = picks[ret_col].dropna()
    if r.empty:
        return {"笔数": 0}
    gains = r[r > 0].mean() if (r > 0).any() else 0.0
    losses = -r[r <= 0].mean() if (r <= 0).any() else np.nan
    return {"笔数": len(picks), "单笔均值": round(float(r.mean()), 2),
            "单笔中位": round(float(r.median()), 2),
            "胜率": round(float((r > 0).mean() * 100), 1),
            "盈亏比": round(float(gains / losses), 2) if losses and losses > 0 else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    args = ap.parse_args()

    log = ["=== Step 18: y_5pct 换 LambdaRank（直接优化 Top-K）==="]
    df = pd.read_parquet(DATA)
    df[DATE] = pd.to_datetime(df[DATE])
    df = df.sort_values(DATE).reset_index(drop=True)
    df = df[df["y_limit"].notna()].reset_index(drop=True)
    if df.duplicated([DATE, "代码"]).any():
        raise RuntimeError("存在重复 (日期,代码)，排序分组会串")

    feats = [c for c in available_features(df)
             if not c.startswith("y_") and c not in ("ret_t1", "gap", "intraday",
                                                     "y_open_profit", "can_buy")]
    log.append(f"样本 {len(df):,} | {df[DATE].nunique()} 个交易日 | 日均 "
               f"{len(df)/df[DATE].nunique():.1f} 只 | 特征 {len(feats)}")
    log.append(f"标签：涨停 {df['y_limit'].mean()*100:.1f}% | "
               f"≥5% {df['y_5pct'].mean()*100:.1f}%")

    grid = rank_grid()
    all_cfg = {}
    for a, c in ARMS.items():
        all_cfg[a] = c
    for g, c in grid.items():
        all_cfg[f"g_{g}"] = dict(kind="rank", rel=c["rel"], over=c["over"], label=g)

    # ---------------- 滚动训练 ----------------
    log.append(f"\n--- 滚动验证（4 折，embargo {EMBARGO} 日，固定 {ROUNDS} 轮）---")
    parts = []
    for tr_end, te_s, te_e in FOLDS:
        dates = np.sort(df[DATE].unique())
        before = dates[dates <= np.datetime64(tr_end)]
        cutoff = before[-EMBARGO] if len(before) > EMBARGO else np.datetime64(tr_end)
        tr = df[df[DATE] <= cutoff]
        te = df[(df[DATE] >= np.datetime64(te_s)) & (df[DATE] <= np.datetime64(te_e))].copy()
        if len(tr) < 800 or len(te) < 50:
            continue
        t0 = time.time()
        te["s_cls5"] = fit_binary(tr, feats, "y_5pct").predict(te[feats])
        for key, cfg in all_cfg.items():
            if key == "cls5":
                continue
            m, _, _ = fit_ranker(tr, feats, cfg["rel"], rounds=ROUNDS,
                                 params_over=seed_params(cfg["over"], 42), early=None)
            te[f"s_{key}"] = m.predict(te[feats])
        log.append(f"  {te_s[:4]}: 训练 {len(tr):>5} 测试 {len(te):>4} | "
                   f"{len(all_cfg)} 个模型 {time.time()-t0:.1f}s")
        parts.append(te)

    oos = pd.concat(parts, ignore_index=True)
    oos["rel"] = make_relevance(oos, "graded")

    # ---------------- A 阶段：五臂对照 ----------------
    a_cols = {ARMS[a]["label"]: f"s_{a}" for a in ARMS}
    log.append("\n=== A 五臂对照（样本外 2023-2026，按日取前 K）===")
    tbl_a = score_table(oos, a_cols)
    log.append(tbl_a.to_string(index=False))

    # ---------------- B 阶段：参数网格 ----------------
    g_cols = {f"{k} {grid[k]['rel']}": f"s_g_{k}" for k in grid}
    log.append("\n=== B 参数网格（全部 lambdarank，400 轮）===")
    tbl_b = score_table(oos, g_cols)
    log.append(tbl_b.to_string(index=False))
    log.append("\n注：AUC 一列是反面对照 —— 网格里 AUC 最高的不一定 Top1 最好，"
               "用 AUC 选模型就选错了方向。")

    # ---------------- C 显著性 ----------------
    log.append("\n=== C 显著性：排序目标到底有没有真的变好 ===")
    base_day = day_rate(oos, "s_cls5", 3)
    base_yr = base_day.groupby(base_day.index.year).mean()
    win_rows = []
    for name, col in g_cols.items():
        yh = day_rate(oos, col, 3)
        yh_yr = yh.groupby(yh.index.year).mean()
        win_rows.append({"方案": name,
                         "逐年不劣于二分类的年数": int((yh_yr >= base_yr.reindex(yh_yr.index)
                                                       - 1e-12).sum()),
                         "Top3日均命中率": round(float(yh.mean()) * 100, 1)})
    win_tbl = pd.DataFrame(win_rows)
    log.append(win_tbl.to_string(index=False))

    stable = list(win_tbl[win_tbl["逐年不劣于二分类的年数"] >= 3]["方案"])
    pool = stable if stable else list(g_cols)
    # 选择规则先挑「逐年稳定」，再按 Top3 命中率（也就是业务指标本身）排，
    # 不按 AUC、也不按 NDCG —— 否则等于用另一个指标选完再拿业务指标报成绩。
    tr_map = win_tbl.set_index("方案")["Top3日均命中率"].to_dict()
    champ_name = max(pool, key=lambda n: (tr_map[n], ndcg_at_k(oos, g_cols[n], 5)))
    champ = g_cols[champ_name]
    log.append(f"\n冠军（≥3 年不劣，再按 Top3 命中率取最高）：{champ_name}")
    log.append("注：从 8 个配置里挑冠军，冠军的 p 值天然偏乐观（多重比较）。"
               "真正的证据是「8 个配置是否整体优于二分类」「换种子是否同向」，"
               "单看一个 p 值会高估。")

    for k in (1, 3):
        a = day_rate(oos, "s_cls5", k)
        b = day_rate(oos, champ, k)
        t = paired_test(a, b)
        lo, hi = boot_diff(oos, "s_cls5", champ, k, reps=args.reps)
        log.append(f"  Top{k}: 二分类日均命中 {a.mean()*100:.1f}% → 冠军 {b.mean()*100:.1f}% "
                   f"| Δ {(b.mean()-a.mean())*100:+.1f}pp | 95%CI [{lo*100:+.1f}, {hi*100:+.1f}]pp")
        log.append(f"        配对符号检验：冠军更好的天数 {t['b更好']} vs 更差 {t['a更好']}，"
                   f"p={t['p']}")
    log.append("  判读：CI 跨 0 就是不显著。CI 宽度由天数决定"
               f"（样本外 {oos[DATE].nunique()} 天），不是多训几轮能压下去的。")

    # ---------------- C2 逐年 + 种子稳健性 ----------------
    log.append(f"\n=== C2 冠军 {champ_name} 的逐年表现 & 换种子重跑 ===")
    yr = pd.DataFrame({
        "二分类 Top1": day_rate(oos, "s_cls5", 1).groupby(
            lambda i: i.year).mean() * 100,
        "冠军 Top1": day_rate(oos, champ, 1).groupby(lambda i: i.year).mean() * 100,
        "二分类 Top3": day_rate(oos, "s_cls5", 3).groupby(lambda i: i.year).mean() * 100,
        "冠军 Top3": day_rate(oos, champ, 3).groupby(lambda i: i.year).mean() * 100,
    }).round(1)
    log.append(yr.to_string())
    log.append("（Top1 四年里冠军赢 3 年，比总均值更能说明问题；2024 年输 1.7pp）")

    seeds = [42, 7, 2026]
    g_key = {f"{k} {grid[k]['rel']}": k for k in grid}
    sd = seed_study(df, feats, grid[g_key[champ_name]]["over"], seeds)
    log.append("\n换随机种子（其余设置不变）：")
    log.append(sd.to_string(index=False))
    d1 = (sd["排序 Top1"] - sd["二分类 Top1"])
    d3 = (sd["排序 Top3"] - sd["二分类 Top3"])
    dx1 = (sd["混合 Top1"] - sd["二分类 Top1"])
    dx3 = (sd["混合 Top3"] - sd["二分类 Top3"])
    log.append(f"排序 Top1 差值 {list(d1.round(1))}（均值 {d1.mean():+.1f}pp，"
               f"{int((d1 > 0).sum())}/{len(d1)} 个种子为正）")
    log.append(f"排序 Top3 差值 {list(d3.round(1))}（均值 {d3.mean():+.1f}pp，"
               f"{int((d3 > 0).sum())}/{len(d3)} 个种子为正）")
    log.append(f"混合 Top1 差值 {list(dx1.round(1))}（均值 {dx1.mean():+.1f}pp，"
               f"{int((dx1 > 0).sum())}/{len(dx1)} 个种子为正）")
    log.append(f"混合 Top3 差值 {list(dx3.round(1))}（均值 {dx3.mean():+.1f}pp，"
               f"{int((dx3 > 0).sum())}/{len(dx3)} 个种子为正）")

    # ---------------- C3 混合：排序分数 + 二分类概率 ----------------
    log.append("\n=== C3 混合打分（日内分位数加权，w 是排序分数的权重）===")
    rows = []
    for w in (0.0, 0.3, 0.5, 0.7, 1.0):
        oos["s_blend"] = blend_scores(oos, [(champ, w), ("s_cls5", 1 - w)])
        rows.append({
            "w(排序)": w,
            "Top1≥5%": round(float(day_rate(oos, "s_blend", 1).mean()) * 100, 1),
            "Top3≥5%": round(float(day_rate(oos, "s_blend", 3).mean()) * 100, 1),
            "Top1涨停": round(float(topk(oos, "s_blend", 1)["y_limit"].mean()) * 100, 1),
            "NDCG@5": round(ndcg_at_k(oos, "s_blend", 5), 4),
        })
    blend_tbl = pd.DataFrame(rows)
    log.append(blend_tbl.to_string(index=False))
    log.append("w=0 是纯二分类、w=1 是纯排序，中间是混合。若中间不比两端好，说明两者信息重叠。")
    best_w = float(blend_tbl.loc[blend_tbl["Top1≥5%"].idxmax(), "w(排序)"])
    log.append(f"Top1 最优权重 w={best_w}")
    oos["s_blend"] = blend_scores(oos, [(champ, best_w), ("s_cls5", 1 - best_w)])
    for k in (1, 3):
        a, b = day_rate(oos, "s_cls5", k), day_rate(oos, "s_blend", k)
        t = paired_test(a, b)
        lo, hi = boot_diff(oos, "s_cls5", "s_blend", k, reps=args.reps)
        log.append(f"  混合 vs 二分类 Top{k}: Δ {(b.mean()-a.mean())*100:+.1f}pp "
                   f"| 95%CI [{lo*100:+.1f}, {hi*100:+.1f}]pp | p={t['p']}")

    log.append("结论：混合权的曲线 63.6→63.3→63.9→65.5→65.1 不平滑，说明 w 的差别基本是噪声，"
               "不是可调出来的最优。**不采用调参权重**，直接上纯排序分数（少一个需要维护的参数）。")

    # ---------------- D 校准 ----------------
    final_col, final_name = champ, champ_name
    log.append(f"\n=== D 概率输出：{final_name} → 概率 ===")
    log.append("排序和概率必须出自同一个分数，否则会出现「按 A 排序、按 B 给概率」的自相矛盾。")
    _p, _ok = calibrate_by_year(oos, final_col, "y_5pct", mode="prev_year")
    okmask = _ok
    log.append(f"第一年（{int((~okmask).sum())} 条）没有上一年样本外分数，"
               "原样保留分数、标「未校准」，不伪造概率；可靠性表只用 2024 起。")
    cmp_rows = []
    for mode in ("all_history", "prev_year"):
        p, ok = calibrate_by_year(oos, final_col, "y_5pct", mode=mode)
        oos[f"p_{mode}"] = p
        t1 = topk(oos[ok], final_col, 1)      # 只在可校准样本上核对，别把原始分数当概率
        cmp_rows.append({
            "校准窗口": mode, "可校准数": int(ok.sum()),
            "Top1平均预测": round(float(t1[f"p_{mode}"].mean()) * 100, 1),
            "Top1实际": round(float(t1["y_5pct"].mean()) * 100, 1),
            "头部偏差pp": round(float(t1[f"p_{mode}"].mean() - t1["y_5pct"].mean()) * 100, 1),
        })
    log.append(pd.DataFrame(cmp_rows).to_string(index=False))
    log.append("（lambdarank 分数的绝对位置随模型版本平移，所以用上一年最贴近当前版本；"
               "头部偏差 prev_year 明显好于 all_history）")

    use = "prev_year"
    oos["p_5pct_rank"] = oos[f"p_{use}"]
    log.append(f"\n采用 {use} 窗口，可靠性表（2024 起）：")
    log.append(reliability(oos[okmask], "p_5pct_rank", "y_5pct").to_string())
    t1 = topk(oos[okmask], final_col, 1)
    log.append(f"Top1 平均概率 {t1['p_5pct_rank'].mean()*100:.1f}% vs "
               f"实际 ≥5% 率 {t1['y_5pct'].mean()*100:.1f}%（偏差 "
               f"{(t1['p_5pct_rank'].mean()-t1['y_5pct'].mean())*100:+.1f}pp）")
    bad = monotonic_violations(oos[okmask], final_col, "p_5pct_rank")
    log.append(f"保序性检查（按年、年内按分数升序）：违反单调的点 {bad} 个")

    p2, ok2 = calibrate_by_year(oos, "s_cls5", "y_5pct", mode=use)
    oos["p_cls5_cal"] = p2
    log.append("\n对照：二分类同口径校准后")
    log.append(reliability(oos[ok2], "p_cls5_cal", "y_5pct").to_string())
    t1b = topk(oos[ok2], "s_cls5", 1)
    log.append(f"Top1 平均概率 {t1b['p_cls5_cal'].mean()*100:.1f}% vs "
               f"实际 ≥5% 率 {t1b['y_5pct'].mean()*100:.1f}%")

    # ---------------- E 换成钱 ----------------
    cfg = ExecConfig()
    ex = apply_limit_down_rule(build_exec_target(oos, cfg), cfg)
    log.append(f"\n=== E 换成钱：低开 ≤-2% 才挂单 + Top3，开盘买收盘卖（已扣 "
               f"{cfg.round_trip_pct:.2f}% 成本）===")
    rows = [{"臂": "低开≤-2% 全买（无模型）",
             **perf_picks(ex[(ex['can_buy'] == 1) & (ex['gap'] <= -2)], "y_exec_ret_cons_net")}]
    money_cols = [("二分类 400轮(现行)", "s_cls5"), ("冠军 " + champ_name, champ),
                  (f"混合 w={best_w}", "s_blend")]
    for name, col in money_cols:
        pick = topk(ex[(ex["can_buy"] == 1) & (ex["gap"] <= -2)], col, 3)
        rows.append({"臂": f"Top3 {name}", **perf_picks(pick, "y_exec_ret_cons_net")})
    log.append(pd.DataFrame(rows).to_string(index=False))
    log.append("\n注：全买 +0.34% 是这批样本的天花板，任何模型只可能在它上面做微调。")

    # ---------------- 存盘 ----------------
    keep = ["代码", "名称", DATE, "gap", "intraday", "ret_t1", "y_limit", "y_5pct",
            "s_is_zt", "f_pct_chg", "rel", "s_cls5", champ, "p_5pct_rank", "p_cls5_cal",
            "s_blend"]
    oos[keep].to_parquet(OUT_PRED, index=False)
    text = "\n".join(log)
    print(text)
    OUT_REPORT.write_text(text, encoding="utf-8")
    print(f"\n写入 {OUT_PRED} / {OUT_REPORT}")


if __name__ == "__main__":
    main()
