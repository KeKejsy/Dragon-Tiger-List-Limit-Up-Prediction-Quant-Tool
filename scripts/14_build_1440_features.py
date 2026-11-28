"""构造 14:40 时点特征，用于「预测会上榜 / 会大涨」。

与 T 日收盘后那套 74 个特征的根本区别：
    这套只能用 14:40 之前的信息。收盘涨幅、全天成交额、最终封板时长全部不可用，
    否则就是未来函数（14:40 你还不知道今天收在多少）。

特征分组
    位置      14:40 涨幅、距涨停还差多少、14:40 价格分位
    量能      14:40 累计成交额、相对前 5 日全天的进度、14:40 换手
    体质      流通市值、股价、T-1 连板数、T-1 涨幅、近 5 日累计涨幅、5 日均线偏离
    资金      近 5 日上榜次数、昨日是否上榜、近 20 日上榜次数
    情绪      当日 14:40 全样本涨幅中位数、14:40 封板家数（同池代理）

标签（只作 y，不进特征）
    to_open        14:40 → T+1 开盘（隔夜，可执行）
    to_t1close     14:40 → T+1 收盘
    y_open2        隔夜 >= 2%（大涨代理）
    y_t1c5         T+1 收盘涨幅 >= 5%
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DAILY_DIR = "data/raw/daily"
OUT = "data/processed/ds1440.parquet"

FEATURES = [
    "x_pct_1440", "x_dist_limit", "x_amt_1440_yi", "x_amt_ratio", "x_turn_1440",
    "x_log_cap", "x_log_price", "x_streak_prev", "x_pct_prev", "x_pct_5d",
    "x_ma5_dev", "x_lhb_5d", "x_lhb_1d", "x_lhb_20d", "x_zt_prev",
]

LABELS = ["to_open", "to_t1close", "y_open2", "y_t1c5"]


def build_daily_ctx() -> pd.DataFrame:
    """从日线算 T-1 及更早的体质特征。逐只算完再拼。"""
    parts = []
    for fn in os.listdir(DAILY_DIR):
        if not fn.endswith(".parquet"):
            continue
        code = fn[:-8]
        try:
            d = pd.read_parquet(f"{DAILY_DIR}/{fn}")
        except Exception:
            continue
        if len(d) < 25:
            continue
        d = d.sort_values("date").reset_index(drop=True)
        c = pd.to_numeric(d["close"], errors="coerce")
        pc = pd.to_numeric(d["pct_chg"], errors="coerce")

        out = pd.DataFrame({"code": code, "date": d["date"]})
        # 连板数：截至当日（含）。后面 shift(1) 才当 T-1 用
        is_zt = (pc >= 9.5).astype(int)
        grp = (is_zt != is_zt.shift()).cumsum()
        streak = is_zt.groupby(grp).cumsum()
        out["streak"] = streak
        out["pct"] = pc
        out["pct5"] = (c / c.shift(5) - 1) * 100
        out["ma5_dev"] = (c / c.rolling(5).mean() - 1) * 100
        out["cap"] = pd.to_numeric(d.get("float_cap"), errors="coerce")
        out["amt"] = pd.to_numeric(d.get("amount"), errors="coerce")
        out["amt_ma5"] = out["amt"].shift(1).rolling(5).mean()
        out["close"] = c
        out["is_zt"] = is_zt
        parts.append(out)

    ctx = pd.concat(parts, ignore_index=True)
    return ctx


def main():
    p = pd.read_parquet("data/processed/p1440_samples.parquet")
    p["date"] = p["date"].astype(str)
    print(f"14:40 样本 {len(p):,} 条")

    ctx = build_daily_ctx()
    # T-1 的值，供 T 日 14:40 使用
    ctx = ctx.sort_values(["code", "date"]).reset_index(drop=True)
    for col in ["streak", "pct", "pct5", "ma5_dev", "cap", "amt_ma5", "is_zt"]:
        ctx[f"lag1_{col}"] = ctx.groupby("code")[col].shift(1)

    # 龙虎榜：历史上榜次数（T-1 及之前）
    lhb = pd.read_parquet("data/raw/lhb/lhb_main_board.parquet")
    lhb["date"] = pd.to_datetime(lhb["上榜日"]).dt.strftime("%Y-%m-%d")
    lhb = lhb.drop_duplicates(["代码", "date"])[["代码", "date"]].rename(columns={"代码": "code"})
    lhb["hit"] = 1
    lhb = lhb.sort_values(["code", "date"])

    # 对每只票的每个上榜日，回溯它之前的上榜次数（不含当日）
    lhb_by_code = {c: np.sort(g["date"].values) for c, g in lhb.groupby("code")}

    df = p.merge(ctx[["code", "date", "lag1_streak", "lag1_pct", "lag1_pct5",
                      "lag1_ma5_dev", "lag1_cap", "lag1_amt_ma5", "lag1_is_zt"]],
                 on=["code", "date"], how="left")

    # 14:40 特征
    df["x_pct_1440"] = df["pct_1440"]
    df["x_dist_limit"] = (1.1 / (1 + df["pct_1440"] / 100) - 1) * 100
    df["x_amt_1440_yi"] = df["amt_1440_yi"]
    df["x_amt_ratio"] = df["amt_1440_yi"] * 1e8 / df["lag1_amt_ma5"].replace(0, np.nan)
    df["x_turn_1440"] = df["amt_1440_yi"] * 1e8 / df["lag1_cap"].replace(0, np.nan) * 100
    df["x_log_cap"] = np.log10(df["lag1_cap"].clip(lower=1e6))
    df["x_log_price"] = np.log10(df["pre"].clip(lower=0.1))
    df["x_streak_prev"] = df["lag1_streak"].fillna(0)
    df["x_pct_prev"] = df["lag1_pct"]
    df["x_pct_5d"] = df["lag1_pct5"]
    df["x_ma5_dev"] = df["lag1_ma5_dev"]
    df["x_zt_prev"] = df["lag1_is_zt"].fillna(0)

    # 历史上榜次数（严格 T-1 及之前）
    def hist_counts(row):
        arr = lhb_by_code.get(row["code"])
        if arr is None:
            return pd.Series({"x_lhb_5d": 0, "x_lhb_1d": 0, "x_lhb_20d": 0})
        d = row["date"]
        before = arr[arr < d]                       # 只看早于 T 日的
        if len(before) == 0:
            return pd.Series({"x_lhb_5d": 0, "x_lhb_1d": 0, "x_lhb_20d": 0})
        last = before[-1]
        n20 = 0
        for x in before[::-1]:
            if (pd.Timestamp(d) - pd.Timestamp(x)).days <= 30:
                n20 += 1
            else:
                break
        n5 = 0
        for x in before[::-1]:
            if (pd.Timestamp(d) - pd.Timestamp(x)).days <= 10:
                n5 += 1
            else:
                break
        return pd.Series({"x_lhb_5d": n5, "x_lhb_1d": int((pd.Timestamp(d) - pd.Timestamp(last)).days <= 3),
                          "x_lhb_20d": n20})

    uniq = df[["code", "date"]].drop_duplicates()
    hc = uniq.apply(hist_counts, axis=1)
    uniq = pd.concat([uniq.reset_index(drop=True), hc.reset_index(drop=True)], axis=1)
    df = df.merge(uniq, on=["code", "date"], how="left")

    # 当日情绪（14:40 同池中位数，14:40 时点可得）
    day = df.groupby("date").agg(x_mkt_pct=("pct_1440", "median"),
                                 x_mkt_zt=("seal_1440", "sum")).reset_index()
    df = df.merge(day, on="date", how="left")
    FEATURES.extend(["x_mkt_pct", "x_mkt_zt"])

    # 标签
    df["y_open2"] = (df["to_open"] >= 2).astype(float)
    df["y_t1c5"] = (df["to_t1close"] >= 5).astype(float)

    df.to_parquet(OUT, index=False)
    print(f"写入 {OUT}: {len(df):,} 行 × {len(df.columns)} 列")
    print(f"特征 {len(FEATURES)} 个")

    # ---------- 单特征分层：能不能把隔夜收益分出正负 ----------
    buy = df[(df.seal_1440 == 0) & (df.pct_1440 >= 3)].copy()
    print(f"\n候选池（14:40 未封板 且 涨幅>=3%）: {len(buy):,} 条")
    print(f"  隔夜均值 {buy.to_open.mean():+.2f}% | 中位 {buy.to_open.median():+.2f}% | "
          f">=2% 占比 {buy.y_open2.mean()*100:.1f}%")

    print("\n" + "=" * 64)
    print("单特征分层（隔夜收益），看有没有可用的区分力")
    print("=" * 64)
    for col in ["x_amt_ratio", "x_turn_1440", "x_log_cap", "x_streak_prev", "x_pct_5d", "x_lhb_5d"]:
        s = buy[buy[col].notna()].copy()
        if len(s) < 500:
            continue
        try:
            s["q"] = pd.qcut(s[col], 5, labels=["Q1低", "Q2", "Q3", "Q4", "Q5高"], duplicates="drop")
        except ValueError:
            continue
        t = s.groupby("q", observed=True).agg(n=("to_open", "size"), 隔夜=("to_open", "mean"),
                                              中位=("to_open", "median"),
                                              大涨=("y_open2", lambda x: x.mean() * 100))
        print(f"\n{col}:")
        print(t.round(2).to_string())


if __name__ == "__main__":
    main()
