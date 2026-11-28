"""LambdaRank：把「按日选股」写成组内排序，直接优化 Top-K。

为什么不是二分类
    AUC 衡量的是**全样本**排序，而我们每天只买前 3 只。
    日内排序对、AUC 差一点也无所谓；反过来 AUC 高、日内排序乱，Top-K 一样烂。
    LambdaRank 把每个交易日当一个 query，组内做 pairwise，权重乘 |ΔNDCG|，
    目标函数和「日内排名」这个真实动作对齐。

三条硬约定（写在这里，避免下次重犯）
    1. group 必须按日期连续排列 —— 统一走 build_query()，不要手拼。
    2. lambdarank 的 label 必须是**非负整数**相关度，不能是带 NaN 的 0/1 浮点。
    3. 相关度分级 0/1/2/3 对应 label_gain 默认值 [0,1,3,7] = 2^rel-1，
       NDCG 用手写实现可逐日核对，不要只信 LightGBM 打印的数。

评估口径
    排序模型必须用 Top-K 指标评估（命中率、组内 NDCG），
    拿 AUC 评估排序模型等于用体重计量身高。
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

DATE = "上榜日"
CODE = "代码"

PARAMS_RANK = dict(
    objective="lambdarank", metric="ndcg", ndcg_eval_at=[5],
    learning_rate=0.03, num_leaves=31, min_data_in_leaf=60,
    feature_fraction=0.8, bagging_fraction=1.0,
    lambda_l2=3.0, lambdarank_truncation_level=10,
    verbose=-1, num_threads=4, seed=42,
)


# ---------------------------------------------------------------- query 结构
def build_query(df: pd.DataFrame, date_col: str = DATE,
                code_col: str = CODE) -> tuple[pd.DataFrame, np.ndarray]:
    """按 [日期, 代码] 稳定排序后切 group。

    返回 (排序后的 df, 每日样本数)。day 的顺序与 df 行序严格一致，
    这是 lambdarank 唯一认的输入格式。
    """
    d = df.sort_values([date_col, code_col], kind="mergesort").reset_index(drop=True)
    group = d.groupby(date_col, sort=False).size().to_numpy(np.int32)
    if int(group.sum()) != len(d):
        raise RuntimeError(f"group 求和 {group.sum()} != 样本数 {len(d)}")
    if (group <= 0).any():
        raise RuntimeError("存在空 group")
    return d, group


def make_relevance(df: pd.DataFrame, mode: str = "graded",
                   limit_col: str = "y_limit", pct5_col: str = "y_5pct",
                   ret_col: str = "ret_t1") -> np.ndarray:
    """生成非负整数相关度。

    binary5  0/1，标签 = 次日涨幅 ≥5%（与旧二分类完全同一定义）
    graded   0 亏损 | 1 涨但<5% | 2 ≥5% | 3 收盘涨停
             涨停放到最高档，是因为它天然是 ≥5% 的子集，且收益最肥；
             档位之间拉开，NDCG 才会优先保住「真涨停」。

    缺标签一律报错，不静默填 0。填 0 等于告诉模型「这天它没涨」，
    而真相是「不知道」，这种脏数据混进去不会被任何指标发现。
    """
    cols = {"graded": [limit_col, pct5_col, ret_col], "binary5": [pct5_col]}
    if mode not in cols:
        raise ValueError(f"未知相关度模式 {mode}")
    missing = [c for c in cols[mode] if c not in df.columns]
    if missing:
        raise ValueError(f"缺少标签列 {missing}")
    na = df[cols[mode]].isna().any(axis=1)
    if na.any():
        raise ValueError(f"{int(na.sum())} 行标签缺失（{cols[mode]}），请先过滤再排序")

    if mode == "binary5":
        y = df[pct5_col].to_numpy(dtype=float)
    else:
        yl = df[limit_col].to_numpy(dtype=float) == 1
        y5 = df[pct5_col].to_numpy(dtype=float) == 1
        up = df[ret_col].to_numpy(dtype=float) >= 0
        y = np.select([yl, y5, up], [3.0, 2.0, 1.0], 0.0)
    return y.astype(np.int32)


# ------------------------------------------------------------------ 排序指标
def _dcg(rel: np.ndarray, k: int) -> float:
    r = np.asarray(rel, dtype=float)[:k]
    if r.size == 0:
        return 0.0
    disc = 1.0 / np.log2(np.arange(2, r.size + 2))
    return float(((2.0 ** r - 1.0) * disc).sum())


def ndcg_at_k(df: pd.DataFrame, score_col: str, k: int = 5,
              date_col: str = DATE, rel_col: str = "rel") -> float:
    """每日 NDCG@k 的均值。当天无正样本（IDCG=0）不参与平均。"""
    vals = []
    for _, g in df.groupby(date_col, sort=False):
        rel = g.sort_values(score_col, ascending=False, kind="mergesort")[rel_col].to_numpy()
        ideal = np.sort(g[rel_col].to_numpy())[::-1]
        idcg = _dcg(ideal, k)
        if idcg <= 0:
            continue
        vals.append(_dcg(rel, k) / idcg)
    return float(np.mean(vals)) if vals else np.nan


def topk(df: pd.DataFrame, score_col: str, k: int,
         date_col: str = DATE) -> pd.DataFrame:
    """每日取分数前 k。组内显式排序，不依赖调用方是否已排好。"""
    d = df.dropna(subset=[score_col])
    d = d.sort_values([date_col, score_col], ascending=[True, False], kind="mergesort")
    return d.groupby(date_col, sort=False).head(k)


def blend_scores(df: pd.DataFrame, terms: list[tuple[str, float]],
                 date_col: str = DATE) -> pd.Series:
    """日内分位数的加权平均，把两个模型的排序投票合起来。

    为什么不直接平均原始分数：lambdarank 分数是任意尺度的 logit 型数值，
    概率是 0~1，直接加权等于让量纲大的那个说了算。
    先转成「当天排第几百分位」再平均，两个模型权重才真的可解释。

    副作用（正面）：分位数每天的分布都一样，所以分数不会随模型版本漂移，
    跨年校准比原始分数稳得多。
    """
    out = pd.Series(0.0, index=df.index)
    for col, w in terms:
        out = out + w * df.groupby(date_col)[col].rank(pct=True)
    return out


def hit_table(df: pd.DataFrame, score_col: str, ks=(1, 3, 5, 10),
              pct5_col: str = "y_5pct", limit_col: str = "y_limit",
              ret_col: str = "ret_t1") -> pd.DataFrame:
    """Top-K 命中率表，外加全池行做基准。"""
    rows = []
    for k in ks:
        t = topk(df, score_col, k)
        rows.append({
            "K": k, "笔数": len(t),
            "涨停率": round(float(t[limit_col].mean()) * 100, 1),
            "≥5%率": round(float(t[pct5_col].mean()) * 100, 1),
            "次日均涨": round(float(t[ret_col].mean()), 2),
            "次日中位": round(float(t[ret_col].median()), 2),
        })
    rows.append({
        "K": "全池", "笔数": len(df),
        "涨停率": round(float(df[limit_col].mean()) * 100, 1),
        "≥5%率": round(float(df[pct5_col].mean()) * 100, 1),
        "次日均涨": round(float(df[ret_col].mean()), 2),
        "次日中位": round(float(df[ret_col].median()), 2),
    })
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- 训练
def seed_params(base: dict | None = None, seed: int = 42) -> dict:
    """把 LightGBM 的四个随机种子**全部**显式钉死。

    踩过的坑：只设 seed 而不设 bagging_seed / feature_fraction_seed 时，
    LightGBM 会自己派生，导致「同一个 seed=42」在两处代码里训出两个模型，
    对比实验里 A 臂和 B 臂实际不是同一个抽样，差值里混进了抽样噪声。
    """
    out = dict(base or {})
    out.update(seed=seed, bagging_seed=seed, feature_fraction_seed=seed,
               data_random_seed=seed)
    return out


def fit_ranker(tr: pd.DataFrame, feats: list[str], rel_mode: str = "graded",
               valid_days: int = 60, rounds: int = 400, early: int | None = None,
               params_over: dict | None = None) -> tuple[lgb.Booster, int, dict]:
    """训练一个 lambdarank。

    early=None 表示不早停，直接跑满 rounds。
    实测：日级 nDCG@5 在 60 天验证集上噪声极大，早停会让轮数变成随机数
    （有折 3 轮就停），所以对比实验一律关掉早停、用固定轮数，
    否则比的是「谁运气好停得早」，不是目标函数。
    """
    tr = tr.reset_index(drop=True).copy()
    need = [DATE, "y_limit", "y_5pct", "ret_t1"]
    n_before = len(tr)
    tr = tr.dropna(subset=[c for c in need if c in tr.columns]).reset_index(drop=True)
    n_drop = n_before - len(tr)
    tr["_rel"] = make_relevance(tr, rel_mode)

    dates = np.sort(tr[DATE].unique())
    use_es = bool(early and early > 0 and len(dates) > valid_days + 20)
    if use_es:
        cut = dates[-valid_days]
        inner, valid = tr[tr[DATE] < cut], tr[tr[DATE] >= cut]
    else:
        inner, valid = tr, tr.iloc[0:0]

    di, gi = build_query(inner)
    params = dict(PARAMS_RANK)
    if params_over:
        params.update(params_over)

    ds = lgb.Dataset(di[feats], label=di["_rel"], group=gi, free_raw_data=False)
    callbacks = [lgb.log_evaluation(0)]
    valid_sets, valid_names = [], []
    if use_es:
        dv, gv = build_query(valid)
        valid_sets = [lgb.Dataset(dv[feats], label=dv["_rel"], group=gv, reference=ds)]
        valid_names = ["valid"]
        callbacks.append(lgb.early_stopping(int(early), verbose=False))

    model = lgb.train(params, ds, num_boost_round=rounds,
                      valid_sets=valid_sets, valid_names=valid_names, callbacks=callbacks)
    best = model.best_iteration or rounds
    info = {"best_iter": int(best), "rel_mode": rel_mode,
            "n_train": len(inner), "n_valid": len(valid), "early_stop": use_es,
            "n_dropped": n_drop}
    return model, int(best), info
