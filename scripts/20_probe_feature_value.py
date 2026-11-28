"""Step 20: 新特征值不值得做 —— 用消融实验回答，不靠感觉。

为什么要有这个脚本
    "加板块联动/席位身份会不会提升 AUC"这种问题，凭直觉答一定是"会"，
    但项目里已经有反例：龙虎榜资金 16 个特征合计只占 16.5% 增益，
    净买额单项排第 48（0.8%）。所以必须实测。

本脚本测的是「块增量」：同一套折、同一套参数，只换特征集，看 AUC 变化。
    base      现有 74 个
    +cooc     加 6 个板块共现特征（只用当日及之前的龙虎榜名单，无未来函数）
    +jg       加机构参与度（需联网拉 stock_lhb_jgmmtj_em，拉不到就跳过）

板块共现怎么构造（不依赖申万分类，避免分类调整带来的未来函数）
    两只票在过去「同一天上过龙虎榜」，就认为它们有关系，共现次数即关系强度。
    每天用**之前**的共现矩阵算特征，算完再把当天名单并入矩阵 —— 严格时序。

两个评估目标，因为它们的答案可能不同
    y_limit      明天收盘涨停（现有主标签）
    y_buy_limit  明天涨停且开盘没封死（你真能买到的涨停）

用法
    ./.venv/Scripts/python.exe scripts/20_probe_feature_value.py
    ./.venv/Scripts/python.exe scripts/20_probe_feature_value.py --no-jg   # 不联网
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features.build import available_features  # noqa: E402
from src.models.rank import seed_params  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/dataset_v1.parquet"
LHB = ROOT / "data/raw/lhb/lhb_main_board.parquet"
JG = ROOT / "data/raw/lhb/jg_participation.parquet"
OUT = ROOT / "data/processed/probe_report.txt"

FOLDS = [("2022-12-31", "2023-01-01", "2023-12-31"),
         ("2023-12-31", "2024-01-01", "2024-12-31"),
         ("2024-12-31", "2025-01-01", "2025-12-31"),
         ("2025-12-31", "2026-01-01", "2026-12-31")]
EMBARGO = 10
ROUNDS = 400
PARAMS = seed_params(dict(objective="binary", metric="auc", learning_rate=0.03,
                          num_leaves=31, min_data_in_leaf=60, feature_fraction=0.8,
                          bagging_fraction=0.8, bagging_freq=5, lambda_l2=3.0,
                          verbose=-1, num_threads=4))

COOC_COLS = ["f_cooc_n", "f_cooc_strength", "f_cooc_zt_n", "f_cooc_zt_w",
             "f_cooc_zt_ratio", "f_cooc_strength_norm"]


# ------------------------------------------------------------ 板块共现特征
def build_cooc(lhb_path: Path = LHB) -> pd.DataFrame:
    """逐日滚动构造共现特征。返回 (代码, 上榜日) → 6 个特征。

    时序严格：第 t 天用 t 之前的共现矩阵算，算完才把 t 的名单并进去。
    """
    d = pd.read_parquet(lhb_path)
    d["上榜日"] = pd.to_datetime(d["上榜日"])
    d["涨停"] = (pd.to_numeric(d["涨跌幅"], errors="coerce") >= 9.5).astype(int)
    # 同日同股多条记录：取涨停标记的最大值，保留一行
    g = d.groupby(["上榜日", "代码"]).agg(涨停=("涨停", "max")).reset_index()
    by_day = {t: sub.set_index("代码")["涨停"] for t, sub in g.groupby("上榜日")}
    days = sorted(by_day)

    cooc: dict[str, dict[str, int]] = defaultdict(dict)
    appear: dict[str, int] = defaultdict(int)      # 该股历史上榜次数
    rows = []
    for t in days:
        today = by_day[t]
        codes = list(today.index)
        is_zt = today.to_dict()
        for i in codes:
            ci = cooc.get(i, {})
            n = 0          # 今天在场的伙伴数
            strength = 0   # 共现次数合计
            zt_w = 0       # 涨停伙伴的共现权重
            zt_n = 0       # 涨停伙伴个数
            for j in codes:
                if j == i:
                    continue
                c = ci.get(j, 0)
                if c <= 0:
                    continue
                n += 1
                strength += c
                if is_zt.get(j, 0):
                    zt_w += c
                    zt_n += 1
            rows.append({
                "代码": i, "上榜日": t,
                "f_cooc_n": n,
                "f_cooc_strength": strength,
                "f_cooc_zt_n": zt_n,
                "f_cooc_zt_w": zt_w,
                "f_cooc_zt_ratio": (zt_w / strength) if strength else 0.0,
                "f_cooc_strength_norm": strength / max(appear[i], 1),
            })
        # 并入当天名单（放在算完之后，避免自己和自己共现）
        for i in codes:
            ci = cooc[i]
            for j in codes:
                if i != j:
                    ci[j] = ci.get(j, 0) + 1
            appear[i] += 1
    out = pd.DataFrame(rows)
    out["上榜日"] = pd.to_datetime(out["上榜日"])
    return out


# -------------------------------------------------------------- 机构参与度
def fetch_jg(start="2020-01-01", end="2026-11-26") -> pd.DataFrame | None:
    """拉机构买卖每日统计。接口按区间返回，一次覆盖多年，成本极低。

    字段含机构买入家数/卖出家数/净额 —— 是「席位身份」最便宜的代理：
    机构专用席位 vs 游资席位的行为差异，不需要 3.4 万次请求就能先探个方向。
    """
    if JG.exists():
        return pd.read_parquet(JG)
    try:
        import akshare as ak
        frames = []
        for y in range(int(start[:4]), int(end[:4]) + 1):
            for seg in ((f"{y}-01-01", f"{y}-06-30"), (f"{y}-07-01", f"{y}-12-31")):
                df = ak.stock_lhb_jgmmtj_em(start_date=seg[0].replace("-", ""),
                                            end_date=seg[1].replace("-", ""))
                if df is not None and len(df):
                    frames.append(df)
        if not frames:
            return None
        j = pd.concat(frames, ignore_index=True)
        j.to_parquet(JG, index=False)
        return j
    except Exception as e:      # 网络/接口变动都退化为跳过，不阻塞主实验
        print(f"[warn] 机构数据拉取失败，跳过该组：{type(e).__name__}: {e}")
        return None


def merge_jg(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    j = fetch_jg()
    if j is None:
        return df, []
    num = j.select_dtypes("number")
    j = j.assign(**{c: pd.to_numeric(j[c], errors="coerce") for c in num.columns})
    col_code = next((c for c in j.columns if "代码" in c), None)
    col_date = next((c for c in j.columns if "日期" in c or "上榜日" in c), None)
    if not col_code or not col_date:
        return df, []
    j["代码"] = j[col_code].astype(str).str.zfill(6)
    j["上榜日"] = pd.to_datetime(j[col_date], errors="coerce")
    keep = {}
    for c in j.columns:
        if c in ("代码", "上榜日", col_date, col_code) or c in ("序号",):
            continue
        if pd.api.types.is_numeric_dtype(j[c]):
            keep[c] = f"jg_{c}"          # rename 的方向是 旧名→新名，别写反
    # 绝对金额按亿元缩放：不缩放的话 2020 和 2026 的树分裂点对不上
    for old, new in list(keep.items()):
        if any(k in old for k in ("总额", "净额", "成交额")):
            j[old] = j[old] / 1e8
    j = j[["代码", "上榜日"] + list(keep.keys())].rename(columns=keep)
    j = j.groupby(["代码", "上榜日"]).mean().reset_index()
    before = len(df)
    df = df.merge(j, on=["代码", "上榜日"], how="left")
    got = [c for c in df.columns if c.startswith("jg_")]
    cov = df[got[0]].notna().mean() if got else 0
    print(f"[jg] 合并 {len(df)} 行（原 {before}），机构字段 {len(got)} 个，覆盖率 {cov*100:.1f}%")
    return df, got


# ------------------------------------------------------------------ 评估
def walk_auc(df: pd.DataFrame, feats: list[str], label: str) -> tuple[float, list]:
    per = []
    for tr_end, te_s, te_e in FOLDS:
        dates = np.sort(df["上榜日"].unique())
        before = dates[dates <= np.datetime64(tr_end)]
        cutoff = before[-EMBARGO] if len(before) > EMBARGO else np.datetime64(tr_end)
        sub = df[df[label].notna()]
        tr = sub[sub["上榜日"] <= cutoff]
        te = sub[(sub["上榜日"] >= np.datetime64(te_s)) & (sub["上榜日"] <= np.datetime64(te_e))]
        if len(tr) < 800 or len(te) < 50:
            continue
        w = np.where(tr["f_is_3day"] == 1, 0.4, 1.0)
        m = lgb.train(PARAMS, lgb.Dataset(tr[feats], label=tr[label], weight=w),
                      num_boost_round=ROUNDS)
        per.append(round(roc_auc_score(te[label], m.predict(te[feats])), 4))
    return float(np.mean(per)) if per else np.nan, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-jg", action="store_true")
    args = ap.parse_args()

    log = ["=== Step 20: 新特征值不值得做（消融实验）==="]
    df = pd.read_parquet(DATA)
    df["上榜日"] = pd.to_datetime(df["上榜日"])

    log.append("构造板块共现特征（1,672 天逐日滚动）...")
    cooc = build_cooc()
    df = df.merge(cooc, on=["代码", "上榜日"], how="left")
    for c in COOC_COLS:
        df[c] = df[c].fillna(0.0)
    log.append(f"共现特征 {len(COOC_COLS)} 个，覆盖 {cooc.shape[0]:,} 个 (代码,日期)")

    jg_cols: list[str] = []
    if not args.no_jg:
        df, jg_cols = merge_jg(df)
        log.append(f"机构参与特征 {len(jg_cols)} 个" if jg_cols else "机构特征未取到，跳过")

    # 两个标签
    df["y_buy_limit"] = np.where(df["y_limit_tradable"].notna(), df["y_limit"], np.nan)
    base_feats = [c for c in available_features(df)
                  if not c.startswith("y_") and c not in
                  ("ret_t1", "gap", "intraday", "y_open_profit", "can_buy")]
    # 有标签的行才参与
    df = df[df["y_limit"].notna()].reset_index(drop=True)

    sets = {"base 74 个": base_feats,
            "+板块共现": base_feats + COOC_COLS}
    if jg_cols:
        sets["+机构参与"] = base_feats + jg_cols
        sets["+共现+机构"] = base_feats + COOC_COLS + jg_cols

    rows = []
    for label, tag in [("y_limit", "涨停"), ("y_buy_limit", "可买涨停")]:
        log.append(f"\n--- 目标：{tag}（{label}，基准率 "
                   f"{df[label].mean()*100:.1f}%）---")
        for name, feats in sets.items():
            auc, per = walk_auc(df, feats, label)
            rows.append({"目标": tag, "特征集": name, "特征数": len(feats),
                         "平均AUC": round(auc, 4), "各折": per})
            log.append(f"  {name:<12} {len(feats):>3} 个  AUC {auc:.4f}  分折 {per}")

    t = pd.DataFrame(rows)
    log.append("\n--- 增量 ---")
    for tag in t["目标"].unique():
        s = t[t["目标"] == tag].set_index("特征集")["平均AUC"]
        base = s["base 74 个"]
        for name in s.index[1:]:
            log.append(f"  {tag:<6} {name:<10} ΔAUC {s[name]-base:+.4f}")
    log.append("\n判读：ΔAUC < 0.005 基本等于白加（换种子就能抖出来）；"
               "> 0.01 才值得投入做数据管道。")

    text = "\n".join(log)
    print(text)
    OUT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
