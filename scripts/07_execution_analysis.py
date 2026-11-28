"""Step 7: 执行可行性核算 —— 龙虎榜信息到底能不能变成钱。

背景
  龙虎榜在 T 日收盘后（约 18:00-20:00）才公布，最早的买入时点是 T+1 开盘。
  所以 T 收盘 → T+1 开盘 这段隔夜跳空，是**拿不到**的。
  本脚本把收益拆成「拿得到的」和「拿不到的」两部分，再按三种执行口径算净值。

执行口径
  E1  T+1 开盘买入 → T+1 收盘卖出      = intraday
  E2  T+1 开盘买入 → T+2 收盘卖出      = 上榜后2日 - gap
  E3  T+1 收盘买入（盘后固定价格 15:05）→ T+2 收盘卖出 = E2 - intraday
  E4  T+1 开盘买入 → T+5 收盘卖出      = 上榜后5日 - gap

成本（单边）
  佣金万 2.5 + 过户费万 0.1 + 卖出印花税千 1 + 滑点（开盘价按 0.15%、收盘价按 0.05%）

输出
  data/processed/execution_report.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC = ROOT / "data" / "processed"
OUT = PROC / "execution_report.txt"

COMMISSION = 0.00025       # 佣金，单边
TRANSFER = 0.00001         # 过户费，单边
STAMP = 0.001              # 印花税，仅卖出
SLIP_OPEN = 0.0015         # 开盘价成交滑点
SLIP_CLOSE = 0.0005        # 收盘价成交滑点


def cost(buy_at_open: bool) -> float:
    """一次完整买卖的成本（%）。"""
    buy_slip = SLIP_OPEN if buy_at_open else SLIP_CLOSE
    return (COMMISSION + TRANSFER + buy_slip) * 100 + (COMMISSION + TRANSFER + STAMP + SLIP_CLOSE) * 100


def build(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["y_limit"].notna()].copy()
    for k in (2, 5, 10):
        d[f"hold{k}"] = pd.to_numeric(d[f"上榜后{k}日"], errors="coerce") - d["gap"]
    d["e1"] = d["intraday"]                       # 开盘买 → 当日收盘
    d["e2"] = d["hold2"]                          # 开盘买 → T+2 收盘
    d["e3"] = d["hold2"] - d["intraday"]          # T+1 收盘买 → T+2 收盘
    d["e4"] = d["hold5"]                          # 开盘买 → T+5 收盘
    d["y"] = pd.to_datetime(d["上榜日"]).dt.year
    return d


def summarize(d: pd.DataFrame, log: list[str]):
    log.append("\n=== 一、收益分解：哪些钱拿得到 ===")
    log.append(f"  样本 {len(d):,} 条（{d['上榜日'].nunique()} 个交易日）")
    rows = [
        ("T 收盘 → T+1 开盘（隔夜，拿不到）", d["gap"]),
        ("T+1 开盘 → T+1 收盘（日内，E1）", d["intraday"]),
        ("T 收盘 → T+1 收盘（合计，含拿不到的隔夜）", d["ret_t1"]),
        ("T+1 开盘 → T+2 收盘（E2）", d["hold2"]),
        ("T+1 开盘 → T+5 收盘（E4）", d["hold5"]),
    ]
    log.append(f"  {'口径':<38}{'均值':>9}{'中位':>9}{'胜率':>8}")
    for name, s in rows:
        s = s.dropna()
        log.append(f"  {name:<38}{s.mean():>+8.2f}%{s.median():>+8.2f}%{(s>0).mean()*100:>7.1f}%")

    log.append("\n=== 二、三种执行口径的成本后收益（每日 Top3，按净买入占成交比排序）===")
    picks = pd.concat([g.nlargest(3, "f_net_buy_ratio") for _, g in d.groupby("上榜日")])
    log.append(f"  样本 {len(picks):,} 笔")
    for col, name, at_open in [("e1", "E1 开盘买→收盘卖", True),
                               ("e2", "E2 开盘买→T+2 收盘", True),
                               ("e3", "E3 T+1收盘买→T+2收盘", False)]:
        s = picks[col].dropna()
        c = cost(at_open)
        log.append(f"  {name:<24} 毛 {s.mean():>+6.2f}%  净 {s.mean()-c:>+6.2f}%  "
                   f"胜率 {(s>0).mean()*100:>5.1f}%  (成本 {c:.2f}%)")

    log.append("\n=== 三、开盘跳空的分组表现：日内是否存在反转 ===")
    bins = [-11, -5, -2, 0, 2, 5, 9.5, 11]
    labels = ["<-5", "-5~-2", "-2~0", "0~2", "2~5", "5~9.5", "一字"]
    d = d.copy()
    d["gap组"] = pd.cut(d["gap"], bins=bins, labels=labels, right=False)
    g = d.groupby("gap组", observed=True).agg(
        样本=("e1", "size"), 隔夜=("gap", "mean"), 日内E1=("e1", "mean"),
        胜率=("e1", lambda s: (s > 0).mean() * 100))
    g["净收益"] = g["日内E1"] - cost(True)
    log.append(g.round(2).to_string())

    log.append("\n=== 四、条件策略预览：上榜 + 低开 → 开盘买入 → 收盘卖出 ===")
    for thr in (-1, -2, -3, -4):
        sub = d[d["gap"] <= thr]
        if len(sub) < 50:
            continue
        s = sub["e1"].dropna()
        per_day = len(sub) / sub["上榜日"].nunique()
        log.append(f"  低开 <= {thr}%: {len(sub):>5} 笔 (日均 {per_day:.2f}) | "
                   f"毛 {s.mean():>+6.2f}% | 净 {s.mean()-cost(True):>+6.2f}% | "
                   f"胜率 {(s>0).mean()*100:>5.1f}%")

    log.append("\n=== 五、分年：这个规律还在不在 ===")
    yr = d.groupby("y").agg(样本=("e1", "size"), 隔夜=("gap", "mean"),
                            日内=("e1", "mean"), 涨停率=("y_limit", "mean"))
    yr["涨停率"] = (yr["涨停率"] * 100).round(1)
    yr["低开日内"] = d[d["gap"] <= -2].groupby("y")["e1"].mean().round(2)
    log.append(yr.round(2).to_string())


def main():
    log = ["=== Step 7: 执行可行性核算 ==="]
    df = pd.read_parquet(PROC / "dataset_v1.parquet")
    d = build(df)

    log.append(f"\n标签口径：收盘涨停率 {d['y_limit'].mean()*100:.2f}%，"
               f"可成交且涨停 {d['y_limit_tradable'].dropna().mean()*100:.2f}%")
    log.append(f"→ {100 - d['y_limit_tradable'].dropna().mean()/d['y_limit'].mean()*100:.1f}% 的涨停"
               f"是一字板，买不到")

    summarize(d, log)

    text = "\n".join(log)
    print(text)
    OUT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
