"""Step 11: 目标函数换成「开盘买 → 收盘卖」，并对比三种训练目标。

上一版教训（必须写在这，否则会重犯）
  用回归预测「平均日内收益」，训出来的模型在低开子集里**不如全买**。
  原因是收益分布是尾巴驱动的：低开≤-2% 的样本里 52% 亏钱，
  全部利润来自 10% 的大涨（>10%）交易。预测均值等于在拟合这个尾巴，
  而排序靠的是尾巴，所以直接预测「会不会大涨」才对口。

三种目标
  reg    y_exec_ret（日内收益，回归）        —— 拟合均值，作为对照
  cls5   intraday >= 5%  的二分类            —— 预测「能赚一波」
  cls10  intraday >= 10% 的二分类            —— 预测「地天板级别」

回测纪律
  按年滚动，训练截至上一年末 + 10 日 embargo，只统计样本外（2023-2026）。
  每个策略都在同样的候选集上比，避免「换了样本还比收益」这种假结论。
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.build import available_features  # noqa: E402
from src.labels.execution import (ExecConfig, apply_limit_down_rule,  # noqa: E402
                                  build_exec_target)

PROC = ROOT / "data" / "processed"
DATA = PROC / "dataset_v1.parquet"
OUT_REPORT = PROC / "exec_report.txt"
OUT_PRED = PROC / "exec_predictions.parquet"
OUT_EQUITY = PROC / "exec_equity.csv"

FOLDS = [("2022-12-31", "2023-01-01", "2023-12-31"),
         ("2023-12-31", "2024-01-01", "2024-12-31"),
         ("2024-12-31", "2025-01-01", "2025-12-31"),
         ("2025-12-31", "2026-01-01", "2026-12-31")]
EMBARGO = 10
TRADING_DAYS = 242

REG_PARAMS = dict(objective="regression", metric="rmse", learning_rate=0.03,
                  num_leaves=15, min_data_in_leaf=50, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=8.0,
                  verbose=-1, seed=42)
CLS_PARAMS = dict(objective="binary", metric="auc", learning_rate=0.03,
                  num_leaves=15, min_data_in_leaf=50, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=8.0,
                  verbose=-1, seed=42)

# 目标一律建立在「保守可执行收益」上：收盘跌停卖不掉的样本顺延到 T+2
TARGETS = {
    "reg": ("y_exec_ret_cons", "regression"),
    "cls5": ("y_big5", "binary"),
    "cls10": ("y_big10", "binary"),
}


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    r = d["y_exec_ret_cons"]
    d["y_big5"] = np.where(d["can_buy"] == 1, (r >= 5).astype(float), np.nan)
    d["y_big10"] = np.where(d["can_buy"] == 1, (r >= 10).astype(float), np.nan)
    return d


def walk_forward(df, feats, target, kind, log):
    dates = np.sort(df["上榜日"].unique())
    parts = []
    for tr_end, te_s, te_e in FOLDS:
        before = dates[dates <= np.datetime64(tr_end)]
        cutoff = before[-EMBARGO] if len(before) > EMBARGO else np.datetime64(tr_end)
        tr = df[(df["上榜日"] <= cutoff) & df[target].notna()]
        te = df[(df["上榜日"] >= np.datetime64(te_s)) &
                (df["上榜日"] <= np.datetime64(te_e)) & df[target].notna()]
        if len(tr) < 800 or len(te) < 50:
            continue
        params = REG_PARAMS if kind == "regression" else CLS_PARAMS
        rounds = 350 if kind == "regression" else 250
        model = lgb.train(params, lgb.Dataset(tr[feats], label=tr[target]),
                          num_boost_round=rounds)
        te = te.copy()
        te["pred"] = model.predict(te[feats])
        if kind == "regression":
            q = spearmanr(te["pred"], te[target]).statistic
            log.append(f"    {te_s[:4]}: 训练 {len(tr):,} 测试 {len(te):,} | RankIC {q:+.4f}")
        else:
            auc = roc_auc_score(te[target], te["pred"])
            log.append(f"    {te_s[:4]}: 训练 {len(tr):,} 测试 {len(te):,} | "
                       f"AUC {auc:.4f} | 正样本率 {te[target].mean()*100:.1f}%")
        parts.append(te)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def pick(d, score_col=None, k=3, gap_max=None, seal_only=False):
    d = d[d["can_buy"] == 1]
    if gap_max is not None:
        d = d[d["gap"] <= gap_max]
    # T 日是否收盘封板 —— T+1 决策时已是已知事实，不构成未来函数
    if seal_only and "s_is_zt" in d.columns:
        d = d[d["s_is_zt"] == 1]
    if d.empty or score_col is None:
        return d
    return pd.concat([g.nlargest(k, score_col) for _, g in d.groupby("上榜日") if len(g)])


def perf(picks, all_dates, name, cost):
    if picks.empty:
        return None
    daily = picks.groupby("上榜日")["y_exec_ret_cons_net"].mean() / 100
    daily = daily.reindex(all_dates, fill_value=0.0)
    eq = (1 + daily).cumprod()
    n = len(daily)
    total = eq.iloc[-1] - 1
    dd = float((eq / eq.cummax() - 1).min())
    sd = daily.std()
    r = picks["y_exec_ret_cons_net"].dropna()
    gains = r[r > 0].mean() if (r > 0).any() else 0
    losses = -r[r <= 0].mean() if (r <= 0).any() else np.nan
    # 收益集中度：最大 10% 的交易贡献了多少总收益
    s = r.sort_values(ascending=False)
    top10 = s.head(max(1, int(len(s) * 0.1))).sum()
    share = top10 / s.sum() * 100 if s.sum() > 0 else np.nan
    return {
        "策略": name, "笔数": len(picks), "日均": round(len(picks) / n, 2),
        "单笔均值": round(float(r.mean()), 2), "单笔中位": round(float(r.median()), 2),
        "胜率": round(float((r > 0).mean() * 100), 1),
        "大涨率": round(float((picks["y_exec_ret_cons"] >= 5).mean() * 100), 1),
        "盈亏比": round(float(gains / losses), 2) if losses and losses > 0 else np.nan,
        "累计%": round(float(total) * 100, 0),
        "最大回撤%": round(dd * 100, 0),
        "夏普": round(float(daily.mean() / sd * np.sqrt(TRADING_DAYS)), 2) if sd > 0 else np.nan,
        "尾部贡献%": round(float(share), 0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    cfg = ExecConfig()
    log = ["=== Step 11: 可执行收益目标 + 回测（v2）==="]
    df = pd.read_parquet(DATA)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    df = df.sort_values("上榜日").reset_index(drop=True)
    df = apply_limit_down_rule(build_exec_target(df, cfg), cfg)
    df = add_targets(df)

    buy = df[df["can_buy"] == 1]
    log.append(f"样本 {len(df):,} | 可买 {len(buy):,} ({len(buy)/len(df)*100:.1f}%) | "
               f"成本 {cfg.round_trip_pct:.2f}%")
    log.append(f"可买样本日内收益：均值 {buy['y_exec_ret'].mean():+.2f}% "
               f"中位 {buy['y_exec_ret'].median():+.2f}% | "
               f"大涨≥5% {buy['y_big5'].mean()*100:.1f}% ≥10% {buy['y_big10'].mean()*100:.1f}%")

    log.append("\n收益结构（低开 ≤ -2% 的样本，按收益档位拆分）：")
    sub = buy[buy["gap"] <= -2]
    tot = sub["y_exec_ret"].sum()
    for lo, hi, name in [(10, 99, ">10%"), (5, 10, "5~10%"), (0, 5, "0~5%"), (-99, 0, "≤0%")]:
        m = sub[(sub["y_exec_ret"] > lo) & (sub["y_exec_ret"] <= hi)]
        log.append(f"  {name:<8} {len(m):>5} 条 ({len(m)/len(sub)*100:>5.1f}%) "
                   f"贡献收益 {m['y_exec_ret'].sum()/tot*100:>7.1f}%")

    feats = [c for c in available_features(df)
             if not c.startswith("y_") and c not in ("can_buy",)]
    log.append(f"\n特征 {len(feats)} 个")

    oos, models = {}, {}
    for key, (target, kind) in TARGETS.items():
        log.append(f"\n--- 目标 {key}（{target}，{kind}）---")
        o = walk_forward(df, feats, target, kind, log)
        if not o.empty:
            oos[key] = o
            models[key] = target
    if not oos:
        print("\n".join(log))
        return

    # 用一个共同的评估底表（reg 的样本外日期），保证各策略可比
    base = oos["reg"] if "reg" in oos else next(iter(oos.values()))
    all_dates = pd.Index(np.sort(base["上榜日"].unique()))
    merged = base[["代码", "上榜日", "gap", "intraday", "y_exec_ret", "y_exec_ret_net",
                   "y_exec_ret_cons", "y_exec_ret_cons_net", "sold_at_limit_down",
                   "can_buy", "y_big5", "f_net_buy_ratio", "s_is_zt"]].copy()
    for key, o in oos.items():
        merged[f"pred_{key}"] = o.set_index(["代码", "上榜日"])["pred"].reindex(
            pd.MultiIndex.from_frame(merged[["代码", "上榜日"]])).to_numpy()

    rng = np.random.default_rng(7)
    merged["_rand"] = rng.random(len(merged))

    strategies = [
        ("A 低开≤-2% 全买（无模型）", pick(merged, None, gap_max=-2.0)),
        ("B 低开≤-3% 全买（无模型）", pick(merged, None, gap_max=-3.0)),
        ("C 同池随机3", pick(merged.assign(_x=merged["_rand"]), "_x", args.topk, gap_max=-2.0)),
        ("D 净买入占比3（低开池）", pick(merged, "f_net_buy_ratio", args.topk, gap_max=-2.0)),
        ("E 回归目标3（低开池）", pick(merged, "pred_reg", args.topk, gap_max=-2.0)),
        ("F 分类≥5%目标3（低开池）", pick(merged, "pred_cls5", args.topk, gap_max=-2.0)),
        ("G 分类≥10%目标3（低开池）", pick(merged, "pred_cls10", args.topk, gap_max=-2.0)),
        ("H 分类≥5%目标3（全样本）", pick(merged, "pred_cls5", args.topk)),
        ("I 低开≤-3% + T日封板（全买）", pick(merged, None, gap_max=-3.0, seal_only=True)),
        ("J 低开≤-4% + T日封板（全买）", pick(merged, None, gap_max=-4.0, seal_only=True)),
        ("K 低开≤-3% + T日封板 + 分类≥5%选3",
         pick(merged, "pred_cls5", args.topk, gap_max=-3.0, seal_only=True)),
    ]
    rows = [perf(p, all_dates, n, cfg.round_trip_pct) for n, p in strategies]
    table = pd.DataFrame([r for r in rows if r])
    log.append("\n=== 回测（仅样本外 2023-2026，等权，开盘买收盘卖，已扣 0.35% 成本）===")
    log.append(table.to_string(index=False))
    log.append("\n注：「累计」是按日满仓复利的结果，对这种尾部驱动的策略会放大得不真实，"
               "看「单笔均值/中位/大涨率/尾部贡献」更有意义。")

    eqs = {}
    for name, p in strategies:
        if p.empty:
            continue
        daily = p.groupby("上榜日")["y_exec_ret_cons_net"].mean() / 100
        eqs[name] = (1 + daily.reindex(all_dates, fill_value=0)).cumprod()
    if eqs:
        pd.DataFrame(eqs).to_csv(OUT_EQUITY, encoding="utf-8-sig")

    log.append("\n=== 分年（F 分类≥5%目标3 + 低开≤-2%）===")
    best = pick(merged, "pred_cls5", args.topk, gap_max=-2.0)
    if not best.empty:
        b = best.assign(年=best["上榜日"].dt.year)
        log.append(b.groupby("年").agg(
            笔数=("y_exec_ret_cons_net", "size"),
            单笔均值=("y_exec_ret_cons_net", "mean"),
            单笔中位=("y_exec_ret_cons_net", "median"),
            胜率=("y_exec_ret_cons_net", lambda s: (s > 0).mean() * 100),
            大涨率=("y_exec_ret_cons", lambda s: (s >= 5).mean() * 100)).round(2).to_string())

    keep = ["代码", "上榜日", "gap", "intraday", "y_exec_ret", "y_exec_ret_net",
            "y_exec_ret_cons", "y_exec_ret_cons_net", "sold_at_limit_down",
            "can_buy", "y_big5", "f_net_buy_ratio"] + [f"pred_{k}" for k in oos]
    merged[keep].to_parquet(OUT_PRED, index=False)
    text = "\n".join(log)
    print(text)
    OUT_REPORT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
