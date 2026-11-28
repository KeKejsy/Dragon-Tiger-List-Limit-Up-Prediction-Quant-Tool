"""每日预测输出：给出 T+1 的「收盘涨停」和「涨幅≥5%」概率，附操作意见。

设计原则（按用户要求）
    1. 预测目标是「T+1 会不会大涨」，**不考虑能不能买进**。
       买不进是执行问题，不该污染概率估计。
    2. 输出三个数：P(收盘涨停)、P(≥5%)、预期开盘跳空（判断高开还是低开）。
    3. 操作意见只作参考，且只用已验证过的规则，不编。

三个模型（同一套 74 个特征，同一套滚动切分）
    y_limit  收盘涨停        二分类
    y_5pct   收盘涨幅 ≥5%    LambdaRank（见下）
    gap      次日开盘跳空    回归（判断高开/低开）

为什么 ≥5% 那条腿换了排序目标（Step 18 的结论）
    二分类的 AUC 是**全样本**排序，而我们每天只在前 17 只里挑前 3 只，
    这是组内排序问题。换成 lambdarank（按日分组、相关度 0/1/2/3，
    truncation=5、leaves=15）后，样本外 Top1 的 ≥5% 命中率
    64.4% → 66.4%，NDCG@5 0.5948 → 0.6066，Top3 56.4% → 57.0%，
    Top3 涨停命中 49.3% → 50.6%，三个随机种子方向一致。
    差异不显著（Top1 的 95%CI [-0.1, +4.2]pp，p≈0.08），但方向和量级都稳定。

    也试过「0.7×排序分位 + 0.3×二分类分位」的混合：Top1 再高 0.4pp，但 w 的曲线
    不平滑（63.6/63.3/63.9/65.5/65.1），判断是噪声，因此不引入这个调参权重。
    纯 lambdarank 在 Top1、Top3、涨停命中、NDCG@5 上都不低于二分类，够简单也够用。

概率必须校准
    AUC 只说明排序好，不代表「预测 40% 就真的 40%」。脚本输出可靠性表，
    并用按年滚动 isotonic（只用当年之前的样本外预测拟合；排序分数用上一年，
    因为它的绝对位置会随模型版本平移）。
    校准拟合在**混合分数**上 —— 排序和概率必须出自同一个分数，
    否则会出现「按 A 排序、按 B 给概率」的自相矛盾。
    实测 Top1 平均预测 67.0% vs 实际 67.4%，保序性 0 违例。

用法
    ./.venv/Scripts/python.exe scripts/16_daily_forecast.py                 # 全量回测 + 校准表
    ./.venv/Scripts/python.exe scripts/16_daily_forecast.py --date 2026-11-25  # 输出该日预测表
    ./.venv/Scripts/python.exe scripts/16_daily_forecast.py --no-rank        # 退回纯二分类对比
"""
import argparse
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features.build import available_features  # noqa: E402
from src.models.calibrate import (calibrate_by_year, head_bias,  # noqa: E402
                                  monotonic_violations, reliability)
from src.models.rank import fit_ranker, seed_params, topk  # noqa: E402

DATA = "data/processed/dataset_v1.parquet"
OUT = Path("data/processed/forecast_oos.parquet")
REPORT = Path("data/processed/forecast_report.txt")

FOLDS = [
    ("2022-12-31", "2023-01-01", "2023-12-31"),
    ("2023-12-31", "2024-01-01", "2024-12-31"),
    ("2024-12-31", "2025-01-01", "2025-12-31"),
    ("2025-12-31", "2026-01-01", "2026-12-31"),
]
EMBARGO = 10
WEIGHT_3DAY = 0.4
ROUNDS = 400

# 排序臂：Step 18 网格里冠军（≥3 年不劣于二分类 + NDCG@5 最高）
RANK_OVER = seed_params({"lambdarank_truncation_level": 5, "num_leaves": 15})

PARAMS_CLS = dict(objective="binary", metric="auc", learning_rate=0.03,
                  num_leaves=31, min_data_in_leaf=60, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=5, lambda_l2=3.0,
                  verbose=-1, num_threads=4)
PARAMS_REG = dict(objective="regression", metric="rmse", learning_rate=0.03,
                  num_leaves=31, min_data_in_leaf=60, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=5, lambda_l2=3.0,
                  verbose=-1, num_threads=4)


def sample_weight(tr: pd.DataFrame) -> np.ndarray:
    return np.where(tr["f_is_3day"] == 1, WEIGHT_3DAY, 1.0)


def walk_forward(df: pd.DataFrame, feats: list[str], log: list,
                 use_rank: bool = True) -> pd.DataFrame:
    """全部目标一起滚动，返回带样本外预测的 DataFrame。"""
    parts = []
    dates_all = np.sort(df["上榜日"].unique())
    for tr_end, te_s, te_e in FOLDS:
        before = dates_all[dates_all <= np.datetime64(tr_end)]
        cutoff = before[-EMBARGO] if len(before) > EMBARGO else np.datetime64(tr_end)
        tr = df[df["上榜日"] <= cutoff]
        te = df[(df["上榜日"] >= np.datetime64(te_s)) &
                (df["上榜日"] <= np.datetime64(te_e))].copy()
        if len(tr) < 800 or len(te) < 50:
            continue

        line = f"  {te_s[:4]}: 训练 {len(tr):>5} 测试 {len(te):>4}"

        # 涨停：二分类（Step 18 里排序目标在这一条上没有优势，不动）
        sub = tr[tr["y_limit"].notna()]
        m = lgb.train(seed_params(PARAMS_CLS), lgb.Dataset(sub[feats], label=sub["y_limit"],
                                              weight=sample_weight(sub)),
                      num_boost_round=ROUNDS)
        te["p_limit"] = m.predict(te[feats])
        auc = roc_auc_score(te["y_limit"], te["p_limit"]) if te["y_limit"].nunique() > 1 else np.nan
        line += f" | AUC_limit {auc:.4f}"

        # ≥5%：二分类 + lambdarank 混合
        sub5 = tr[tr["y_5pct"].notna()]
        m5 = lgb.train(seed_params(PARAMS_CLS), lgb.Dataset(sub5[feats], label=sub5["y_5pct"],
                                               weight=sample_weight(sub5)),
                       num_boost_round=ROUNDS)
        te["p_5pct_bin"] = m5.predict(te[feats])
        if use_rank:
            mr, _, _ = fit_ranker(tr, feats, "graded", rounds=ROUNDS, params_over=RANK_OVER)
            te["s_rank5"] = mr.predict(te[feats])
            te["s_5pct"] = te["s_rank5"]
        else:
            te["s_5pct"] = te["p_5pct_bin"]
        auc5 = roc_auc_score(te["y_5pct"], te["s_5pct"]) if te["y_5pct"].nunique() > 1 else np.nan
        line += f" | AUC_5pct {auc5:.4f}"

        # 隔夜跳空：回归
        sub = tr[tr["gap"].notna()]
        mg = lgb.train(seed_params(PARAMS_REG), lgb.Dataset(sub[feats], label=sub["gap"],
                                               weight=sample_weight(sub)),
                       num_boost_round=ROUNDS)
        te["pred_gap"] = mg.predict(te[feats])
        line += f" | MAE_gap {float(np.abs(te['pred_gap'] - te['gap']).mean()):.2f}"
        log.append(line)
        parts.append(te)

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def advice(row) -> str:
    """操作意见。只用已验证过的规则，不编。"""
    parts = []
    sealed = row.get("s_is_zt") == 1
    gap = row.get("pred_gap", np.nan)

    if sealed:
        parts.append("T日封板")
    else:
        parts.append("T日未封板")

    if pd.notna(gap):
        if gap >= 5:
            parts.append("预期大幅高开，难成交")
        elif gap >= 2:
            parts.append("预期高开，别追")
        elif gap >= -1:
            parts.append("预期平开")
        else:
            parts.append(f"预期低开{gap:.1f}%")

    if sealed and pd.notna(gap) and gap <= 0:
        parts.append("低开≤3%可买(已验证+0.52%)")
    elif not sealed:
        parts.append("未封板，低开也只有-0.13%，建议观望")
    return " · ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="输出该交易日的预测表")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--no-rank", action="store_true", help="退回纯二分类，用于对照")
    args = ap.parse_args()

    log = ["=== 每日预测：T+1 涨停 / ≥5% 概率 ==="]
    df = pd.read_parquet(DATA)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    df = df.sort_values("上榜日").reset_index(drop=True)
    df = df[df["y_limit"].notna()].reset_index(drop=True)

    feats = [c for c in available_features(df)
             if not c.startswith("y_") and c not in ("ret_t1", "gap", "intraday",
                                                     "y_open_profit", "can_buy")]
    log.append(f"样本 {len(df):,} | 特征 {len(feats)} | "
               f"涨停率 {df['y_limit'].mean()*100:.1f}% | ≥5%率 {df['y_5pct'].mean()*100:.1f}%")
    log.append("≥5% 打分 = LambdaRank（按日分组、相关度 0/1/2/3、truncation=5、leaves=15）"
               + ("　【--no-rank：已退回纯二分类】" if args.no_rank else ""))

    log.append("\n--- 滚动验证（每年一折，embargo 10 日）---")
    oos = walk_forward(df, feats, log, use_rank=not args.no_rank)
    if oos.empty:
        print("\n".join(log))
        return

    # ---------------- 校准 ----------------
    log.append("\n--- 概率校准（按年滚动 isotonic，只用更早年份的样本外预测）---")
    oos["p_limit_cal"], ok_lim = calibrate_by_year(oos, "p_limit", "y_limit")
    # 排序分数的绝对位置会随模型版本平移，校准窗口只用上一年（实测头部偏差更小）
    p5, ok5 = calibrate_by_year(oos, "s_5pct", "y_5pct", mode="prev_year")
    oos["p_5pct_cal"] = np.where(ok5, p5, oos["p_5pct_bin"])
    oos["p_5pct_ok"] = ok5
    if (~ok5).any():
        log.append(f"注：{int((~ok5).sum()):,} 条（{int(oos.loc[~ok5, '上榜日'].dt.year.min())} 年）"
                   "没有历史可校准，P(≥5%) 退回二分类概率，仅影响最早一折的回测")

    log.append("\np_limit_cal（y_limit）")
    log.append(reliability(oos, "p_limit_cal", "y_limit").to_string())
    log.append(f"\np_5pct_cal（y_5pct，只统计可校准的 {int(ok5.sum()):,} 条，"
               "2023 年的兜底行不计入）")
    log.append(reliability(oos[ok5], "p_5pct_cal", "y_5pct").to_string())

    for col, lab, ok in [("p_limit_cal", "y_limit", ok_lim), ("p_5pct_cal", "y_5pct", ok5)]:
        h = head_bias(oos[ok], "s_5pct" if lab == "y_5pct" else "p_limit", col, lab, 1)
        log.append(f"{lab} 头部（每日第 1 名）：预测 {h['预测']}% vs 实际 {h['实际']}% "
                   f"（{h['偏差pp']:+.1f}pp，{h['笔数']} 天）")
    bad = monotonic_violations(oos[ok5], "s_5pct", "p_5pct_cal")
    log.append(f"保序性检查（按年、年内按分数升序）：违反单调的点 {bad} 个")

    # ---------------- Top-K ----------------
    log.append("\n--- Top-K 命中率（样本外，按日取前 K，按 5% 分数排序）---")
    rows = []
    for k in (1, 3, 5, 10):
        t = topk(oos, "s_5pct", k)
        rows.append({"TopK": k, "笔数": len(t),
                     "涨停率": round(float(t["y_limit"].mean()) * 100, 1),
                     "≥5%率": round(float(t["y_5pct"].mean()) * 100, 1),
                     "次日均涨": round(float(t["ret_t1"].mean()), 2),
                     "次日中位": round(float(t["ret_t1"].median()), 2)})
    rows.append({"TopK": "全池", "笔数": len(oos),
                 "涨停率": round(float(oos["y_limit"].mean()) * 100, 1),
                 "≥5%率": round(float(oos["y_5pct"].mean()) * 100, 1),
                 "次日均涨": round(float(oos["ret_t1"].mean()), 2),
                 "次日中位": round(float(oos["ret_t1"].median()), 2)})
    log.append(pd.DataFrame(rows).to_string(index=False))

    oos.to_parquet(OUT, index=False)
    log.append(f"\n写入 {OUT}")

    # ---------------- 单日预测表 ----------------
    if args.date:
        day = oos[oos["上榜日"] == pd.Timestamp(args.date)].copy()
        if day.empty:
            avail = sorted(oos["上榜日"].dt.strftime("%Y-%m-%d").unique())[-5:]
            log.append(f"\n{args.date} 无样本外预测。最近可用日期：{avail}")
        else:
            day = day.sort_values("s_5pct", ascending=False).head(args.top)
            log.append(f"\n\n{'='*74}")
            log.append(f"  {args.date} 盘后预测 · T+1 交易日")
            log.append(f"{'='*74}")
            log.append(f"{'代码':<8}{'名称':<9}{'P(涨停)':>8}{'P(≥5%)':>8}{'预期开盘':>9}"
                       f"{'T日涨幅':>9}  操作意见")
            log.append("-" * 74)
            for _, r in day.iterrows():
                nm = str(r.get("名称", ""))[:7]
                log.append(
                    f"{r['代码']:<8}{nm:<9}"
                    f"{r['p_limit_cal']*100:>7.0f}%{r['p_5pct_cal']*100:>7.0f}%"
                    f"{r['pred_gap']:>+8.1f}%{r['f_pct_chg']*100:>+8.1f}%  "
                    f"{advice(r)}")
            log.append("-" * 74)
            log.append("按 5% 分数降序。概率已按年滚动校准，可直接当频率理解。")
            log.append("「预期开盘」是回归点估计，误差约 3pp，只用来看方向。")

            # 副表：低开候选 —— 唯一有正期望的那批
            low = oos[oos["上榜日"] == pd.Timestamp(args.date)].copy()
            low = low[low["pred_gap"] <= 0].sort_values("s_5pct", ascending=False)
            log.append(f"\n{'-'*74}")
            log.append("  【低开候选】预期明日低开 —— 只有这批值得挂条件单")
            log.append(f"{'-'*74}")
            if low.empty:
                log.append("  今日无预期低开的标的。全部预期高开，按已验证的规则不应追高。")
            else:
                log.append(f"{'代码':<8}{'名称':<9}{'P(涨停)':>8}{'P(≥5%)':>8}"
                           f"{'预期开盘':>9}{'T收盘':>8}{'触发价':>8}{'股数(1万)':>10}")
                log.append("-" * 74)
                for _, r in low.head(8).iterrows():
                    nm = str(r.get("名称", ""))[:7]
                    close = float(r["收盘价"])
                    trig = round(close * 0.97, 2)
                    shares = int(10000 / trig // 100 * 100) if trig > 0 else 0
                    log.append(
                        f"{r['代码']:<8}{nm:<9}"
                        f"{r['p_limit_cal']*100:>7.0f}%{r['p_5pct_cal']*100:>7.0f}%"
                        f"{r['pred_gap']:>+8.1f}%{close:>8.2f}{trig:>8.2f}{shares:>10}")
                log.append("-" * 74)
                log.append("  买入规则：明日开盘价 ≤ 触发价才买，否则放弃；T+2 卖出。")
                log.append("  一元跌停无法成交，直接跳过。实测单笔 +0.53%（已扣 0.35% 成本）。")

    REPORT.write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
