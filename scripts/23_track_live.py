"""实盘跟踪：把每日存档的预测和事后实际结果对齐，回答「模型还行不行」。

和回测的区别：回测是拿历史数据重放，这里是**预测先落盘、结果后到**，
中间没有回旋余地，是唯一能证伪模型的证据。

用法：
    ./.venv/Scripts/python.exe scripts/23_track_live.py
    ./.venv/Scripts/python.exe scripts/23_track_live.py --exclude-extreme
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data/processed/forecast_history.parquet"
DATA = ROOT / "data/processed/dataset_v1.parquet"
OUT = ROOT / "data/processed/live_track_report.txt"
DETAIL = ROOT / "data/processed/live_track_detail.csv"

# 回测基准（2023-2026 样本外，938 天）。实盘偏离这些数就要警惕。
BACKTEST = {"top1_limit": 0.598, "top3_limit": 0.501, "top1_5pct": 0.650,
            "auc_limit": 0.7335, "pool_limit": 0.249}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 区间。n 很小时比正态近似可靠得多。"""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = p + z ** 2 / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return ((c - h) / d, (c + h) / d)


def mde(n: int, p0: float, power: float = 0.8, alpha: float = 0.05) -> float:
    """n 个观测、真实水平掉到多少才可能被检出（单边）。

    这是「多久能下结论」的量化答案：n 天只能检出 mde 这么大的下滑，
    更小的差异和噪声分不开。
    """
    if n == 0:
        return np.nan
    return (norm.ppf(1 - alpha) + norm.ppf(power)) * np.sqrt(p0 * (1 - p0) / n)


def days_needed(delta: float, p0: float, power: float = 0.8,
                alpha: float = 0.05) -> int:
    """要检出 delta 这么大的下滑，需要多少个观测日。"""
    p1 = p0 - delta
    za, zb = norm.ppf(1 - alpha), norm.ppf(power)
    num = (za * np.sqrt(p0 * (1 - p0)) + zb * np.sqrt(p1 * (1 - p1))) ** 2
    return int(np.ceil(num / delta ** 2))


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """秩和法算 AUC，避免为几十个点引入 sklearn 依赖。"""
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    ok = ~(np.isnan(s) | np.isnan(y))
    y, s = y[ok], s[ok]
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load(exclude_extreme: bool) -> tuple[pd.DataFrame, list[str]]:
    log: list[str] = []
    if not HIST.exists():
        return pd.DataFrame(), ["还没有任何预测存档，先跑一次 16_daily_forecast.py"]

    hist = pd.read_parquet(HIST)
    hist["上榜日"] = pd.to_datetime(hist["上榜日"])
    df = pd.read_parquet(DATA)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    df["代码"] = df["代码"].astype(str).str.zfill(6)
    hist["代码"] = hist["代码"].astype(str).str.zfill(6)

    keep = ["代码", "上榜日", "y_limit", "y_5pct", "ret_t1", "gap", "y_limit_tradable"]
    real = df[[c for c in keep if c in df.columns]].drop_duplicates(["代码", "上榜日"])
    m = hist.merge(real, on=["代码", "上榜日"], how="left")

    if exclude_extreme and "extreme" in m.columns:
        n0 = m["上榜日"].nunique()
        m = m[m["extreme"].fillna(0) == 0]
        log.append(f"已剔除极端日：{n0} → {m['上榜日'].nunique()} 个交易日\n")

    log.append(f"存档 {len(hist):,} 行 / {hist['上榜日'].nunique()} 个交易日")
    done = m[m["y_limit"].notna()]
    log.append(f"已有结果 {len(done):,} 行 / {done['上榜日'].nunique()} 个交易日")
    pend = m[m["y_limit"].isna()]
    if len(pend):
        ds = sorted(pend["上榜日"].dt.strftime("%Y-%m-%d").unique())
        log.append(f"待出结果 {len(pend):,} 行（{', '.join(ds)}）—— 次日收盘后才会进数据集")
    return done, log


def per_day(d: pd.DataFrame) -> pd.DataFrame:
    """一个交易日一行。Top-K 按生产口径 s_5pct 排（不是按 p_limit）。"""
    if not len(d):
        return pd.DataFrame()
    rows = []
    for day, g in d.groupby("上榜日"):
        g = g.sort_values("s_5pct", ascending=False)
        t1, t3 = g.head(1), g.head(3)
        tradable = g["y_limit_tradable"].notna() if "y_limit_tradable" in g else None
        rows.append({
            "上榜日": day,
            "候选数": len(g),
            "基准涨停率": g["y_limit"].mean(),
            "Top1代码": t1["代码"].iloc[0],
            "Top1名称": str(t1["名称"].iloc[0]) if "名称" in t1 else "",
            "Top1预测涨停": float(t1["p_limit_cal"].iloc[0]),
            "Top1预测5pct": float(t1["p_5pct_cal"].iloc[0]),
            "Top1涨停": int(t1["y_limit"].iloc[0]),
            "Top1_5pct": int(t1["y_5pct"].iloc[0]),
            "Top1次日涨幅": float(t1["ret_t1"].iloc[0]),
            "Top1可买": int(tradable.iloc[0]) if tradable is not None else np.nan,
            "Top3涨停率": float(t3["y_limit"].mean()),
            "Top3_5pct率": float(t3["y_5pct"].mean()),
            "极端日": int(g["extreme"].iloc[0]) if "extreme" in g else 0,
        })
    return pd.DataFrame(rows).sort_values("上榜日").reset_index(drop=True)


def calibrate_table(d: pd.DataFrame, prob: str, label: str) -> pd.DataFrame:
    bins = [0, .2, .4, .6, .8, 1.0001]
    cuts = pd.cut(d[prob], bins, right=False,
                  labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"])
    g = d.groupby(cuts, observed=True).agg(
        笔数=(label, "size"), 预测均值=(prob, "mean"), 实际=(label, "mean"))
    g["偏差pp"] = (g["预测均值"] - g["实际"]) * 100
    g["预测均值"] = g["预测均值"] * 100
    g["实际"] = g["实际"] * 100
    g.index.name = "预测概率区间"
    return g.round(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-extreme", action="store_true",
                    help="剔除极端日（全池外推被判定的那些天）")
    args = ap.parse_args()

    done, log = load(args.exclude_extreme)
    log.insert(0, "=== 实盘跟踪：存档预测 vs 事后实际 ===")

    if not len(done):
        log.append("\n还没有可评估的交易日。等下一交易日收盘、跑完 21→03→05 之后再来看。")
        text = "\n".join(log)
        OUT.write_text(text, encoding="utf-8", newline="\n")
        print(text)
        return

    day = per_day(done)
    day.to_csv(DETAIL, index=False, encoding="utf-8-sig")

    n_day = len(day)
    log.append(f"\n=== A 逐日（按 s_5pct 排序，共 {n_day} 天）===")
    show = day.copy()
    for c in ("基准涨停率", "Top1预测涨停", "Top1预测5pct", "Top3涨停率", "Top3_5pct率"):
        show[c] = (show[c] * 100).round(1)
    show["上榜日"] = show["上榜日"].dt.strftime("%m-%d")
    log.append(show[["上榜日", "候选数", "基准涨停率", "Top1代码", "Top1名称",
                     "Top1预测涨停", "Top1涨停", "Top1次日涨幅", "Top3涨停率",
                     "极端日"]].to_string(index=False))

    # ---- B 汇总 ----
    k1 = int(day["Top1涨停"].sum())
    k1_5 = int(day["Top1_5pct"].sum())
    lo1, hi1 = wilson(k1, n_day)
    t3 = day["Top3涨停率"].mean()
    t3_lo, t3_hi = wilson(int(round(day["Top3涨停率"].sum())), n_day)

    log.append(f"\n=== B 汇总（{n_day} 个交易日）===")
    log.append(f"  Top1 涨停率   {k1/n_day*100:5.1f}%  95%CI [{lo1*100:.1f}, {hi1*100:.1f}]"
               f"  | 回测 {BACKTEST['top1_limit']*100:.1f}%")
    log.append(f"  Top1 ≥5%率    {k1_5/n_day*100:5.1f}%"
               f"  | 回测 {BACKTEST['top1_5pct']*100:.1f}%")
    log.append(f"  Top3 涨停率   {t3*100:5.1f}%  95%CI [{t3_lo*100:.1f}, {t3_hi*100:.1f}]"
               f"  | 回测 {BACKTEST['top3_limit']*100:.1f}%（逐日平均口径，与回测的笔数口径略有差异）")
    log.append(f"  当日基准率    {day['基准涨停率'].mean()*100:5.1f}%"
               f"  | 回测全池 {BACKTEST['pool_limit']*100:.1f}%")
    log.append(f"  Top1 次日均涨 {day['Top1次日涨幅'].mean():+5.2f}%")

    a_lim = auc(done["y_limit"], done["s_5pct"])
    a_5 = auc(done["y_5pct"], done["s_5pct"])
    log.append(f"\n  跨日汇总 AUC（把所有天的样本堆起来算，样本 {len(done):,} 条）：")
    log.append(f"    P(涨停)   {a_lim:.4f}  | 回测 {BACKTEST['auc_limit']:.4f}")
    log.append(f"    P(≥5%)    {a_5:.4f}  | 回测约 0.61（排序分数口径）")
    log.append("    AUC 是这里最灵敏的指标：每天 30 只 × 20 天就有 600 个观测，")
    log.append("    比只看 Top1（每天 1 个观测）能早得多地发现排序变差。")

    # ---- B2 样本来源：真落盘 vs 事后补跑 ----
    # 这一段的用途很明确：补跑出来的结果本质是回测。如果两者能对上，
    # 说明补跑可以当参考；如果差很多，说明补跑不可信（口径漂移或未来函数）。
    if "backfilled" in done.columns:
        bf = done["backfilled"].fillna(0).astype(int)
        n_real = done.loc[bf == 0, "上榜日"].nunique()
        n_bf = done.loc[bf == 1, "上榜日"].nunique()
        log.append(f"\n=== B2 样本来源 ===")
        log.append(f"  真落盘 {n_real} 天 / 事后补跑 {n_bf} 天")
        if n_real and n_bf:
            for tag, mask in (("真落盘", bf == 0), ("补跑  ", bf == 1)):
                sub = done[mask]
                d2 = per_day(sub)
                log.append(f"    {tag}: Top1 涨停 {d2['Top1涨停'].mean()*100:5.1f}% "
                           f"（{len(d2)} 天）| AUC {auc(sub['y_limit'], sub['s_5pct']):.4f}")
            if n_real < 20:
                log.append(f"    真落盘只有 {n_real} 天，**无法对照**。想让补跑结论站得住，")
                log.append("    至少要先积累 20 天真落盘样本当基准。")
            else:
                log.append("    两者接近 → 补跑可以当参考；差很多 → 补跑不可信。")
        elif n_bf and not n_real:
            log.append("  ⚠️ 当前**全部是补跑样本**，这些数字等价于一次回测，")
            log.append("     不是前瞻验证 —— 它证明不了模型没有偷看未来。")

    # ---- C 校准 ----
    log.append("\n=== C 校准：说 60% 的那批，实际是多少 ===")
    log.append("P(涨停)")
    log.append(calibrate_table(done, "p_limit_cal", "y_limit").to_string())
    log.append("\nP(≥5%)")
    log.append(calibrate_table(done, "p_5pct_cal", "y_5pct").to_string())
    brier = float(np.mean((done["p_limit_cal"] - done["y_limit"]) ** 2))
    base = float(done["y_limit"].mean())
    brier_base = float(np.mean((base - done["y_limit"]) ** 2))
    log.append(f"\nBrier {brier:.4f}（把全池基准率 {base*100:.1f}% 当常数猜是 {brier_base:.4f}）")
    if brier < brier_base:
        log.append(f"  优于基准 {(brier_base - brier) / brier_base * 100:.1f}%，"
                   "概率里确实有信息量（Brier 越小越好）。")
    else:
        log.append("  **比基准还差** → 概率不如直接报历史基准率，别当频率用。")

    # ---- D 能不能下结论 ----
    log.append("\n=== D 现在能不能说「模型坏了」 ===")
    need15 = days_needed(0.15, BACKTEST["top1_limit"])
    need10 = days_needed(0.10, BACKTEST["top1_limit"])
    log.append(f"  每天只有 1 个 Top1 观测，样本极慢：")
    log.append(f"    要检出 15pp 的下滑（59.8%→44.8%）需要 {need15} 个交易日")
    log.append(f"    要检出 10pp 的下滑（59.8%→49.8%）需要 {need10} 个交易日")
    log.append(f"  已积累 {n_day} 天，当前能检出的最小下滑 {mde(n_day, BACKTEST['top1_limit'])*100:.1f}pp")
    if n_day < 30:
        log.append("  判读：现在任何 Top1 命中率的波动都在噪声里，**不要据此停用模型**。")
        log.append("  这阶段只做一件事：确认没有硬故障（数据没补上、预测全是极端值、")
        log.append("  候选数长期为 0），性能好坏先不下结论。")
    else:
        log.append("  判读：样本到 30 天以上，可以开始看趋势，但结论仍偏弱。"
                   "优先看 AUC 和校准，不要只盯 Top1。")

    # ---- E 极端日 ----
    if "极端日" in day and day["极端日"].sum():
        n_ex = int(day["极端日"].sum())
        log.append(f"\n=== E 极端日 ===")
        log.append(f"  {n_ex}/{n_day} 天触发过极端日回退。这些天的全池概率是外推值，")
        log.append(f"  算性能时建议用 --exclude-extreme 单独看一遍。")
        sub = day[day["极端日"] == 1]
        log.append(f"  极端日 Top1 涨停率 {sub['Top1涨停'].mean()*100:.1f}%"
                   f" vs 正常日 {day[day['极端日']==0]['Top1涨停'].mean()*100 if n_ex<n_day else float('nan'):.1f}%")

    log.append(f"\n明细已存 → {DETAIL}")
    text = "\n".join(log)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
