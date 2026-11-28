"""概率校准：把模型分数变成「能当频率读」的概率。

三条纪律
    1. **按年滚动**：给 2025 年校准，只能用 2024 及更早的样本外预测。
       拿当年数据拟合再评估当年，等于自己给自己发合格证。
    2. **第一年不伪造**：没有历史就原样返回分数并标 ok=False。
       曾经用 rank(pct=True) 顶替概率，结果 Top1 显示 98.9% 而实际 63.9%。
    3. **保序性必须验**：isotonic 单调，校准后日内排序不应改变；
       检查要**按年**做，跨年混排没有意义（每年是独立的映射）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

DATE = "上榜日"


def calibrate_by_year(df: pd.DataFrame, score_col: str, label: str,
                      mode: str = "all_history",
                      date_col: str = DATE) -> tuple[pd.Series, pd.Series]:
    """按年滚动 isotonic。返回 (概率, 是否真的校准过)。

    mode="all_history"  用全部历史年份（样本多；分数分布稳定时首选）
    mode="prev_year"    只用上一年（模型版本相邻；原始分数跨版本漂移时更稳）
    """
    out = pd.Series(index=df.index, dtype=float)
    ok = pd.Series(False, index=df.index)
    years = sorted(df[date_col].dt.year.unique())
    for i, y in enumerate(years):
        cur = df[date_col].dt.year == y
        if mode == "prev_year":
            if i == 0:
                out[cur] = df.loc[cur, score_col]
                continue
            hist = df[df[date_col].dt.year == years[i - 1]]
        else:
            hist = df[df[date_col].dt.year < y]
        if len(hist) < 400 or hist[label].nunique() < 2:
            out[cur] = df.loc[cur, score_col]
            continue
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        ir.fit(hist[score_col], hist[label])
        out[cur] = ir.predict(df.loc[cur, score_col])
        ok[cur] = True
    return out, ok


def reliability(df: pd.DataFrame, prob_col: str, label: str, bins: int = 5) -> pd.DataFrame:
    """可靠性表：预测分桶 vs 实际正样本率。两列接近才算校准好了。"""
    d = df[df[label].notna()].copy()
    d["桶"] = pd.qcut(d[prob_col], bins, labels=[f"Q{i+1}" for i in range(bins)],
                      duplicates="drop")
    t = d.groupby("桶", observed=True).agg(样本=(label, "size"),
                                          预测均值=(prob_col, "mean"),
                                          实际正率=(label, "mean"))
    t["预测均值"] = (t["预测均值"] * 100).round(1)
    t["实际正率"] = (t["实际正率"] * 100).round(1)
    return t


def head_bias(df: pd.DataFrame, score_col: str, prob_col: str, label: str,
              k: int = 1, date_col: str = DATE) -> dict:
    """头部（每日前 k）的预测 vs 实际。整体五分位对得上不代表最上面那档对。"""
    d = df.dropna(subset=[score_col])
    d = d.sort_values([date_col, score_col], ascending=[True, False], kind="mergesort")
    top = d.groupby(date_col, sort=False).head(k)
    return {"笔数": len(top), "预测": round(float(top[prob_col].mean()) * 100, 1),
            "实际": round(float(top[label].mean()) * 100, 1),
            "偏差pp": round(float(top[prob_col].mean() - top[label].mean()) * 100, 1)}


def monotonic_violations(df: pd.DataFrame, score_col: str, prob_col: str,
                         date_col: str = DATE) -> int:
    """按年检查保序性：年内按分数升序，概率不得下降。正常运行应返回 0。"""
    bad = 0
    for _, g in df.groupby(df[date_col].dt.year):
        s = g.sort_values(score_col, kind="mergesort")[prob_col]
        bad += int((s.diff() < -1e-9).sum())
    return bad
