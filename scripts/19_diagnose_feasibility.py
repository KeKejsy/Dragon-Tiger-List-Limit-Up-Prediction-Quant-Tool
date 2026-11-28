"""Step 19: 三个"判决性"诊断 —— 决定这个策略还有没有救，而不是继续调模型。

为什么先做这个而不是继续做特征
    Step 18 已经把「换目标函数」这条路的收益榨干（+1.5pp，不显著）。
    现在卡住的不是模型精度，是三件**方向性**的事：
      1. 是不是只算了最短的持有期？项目一直只算 N=1（日内）和 N=2（跌停顺延），
         但标签里本来就有 上榜后5日 / 10日。若中周期能盖住 -1.9% 的隔夜劣势，
         策略形态就从「日内博弈」变成「周度持有」——容量、盯盘、回撤全都变。
      2. -77% 的回撤是均匀失血，还是集中在一两段？若是后者且当时可识别，
         加一层情绪闸门就能上线；若是前者，这条路就该放弃。
      3. 单笔优势只有 +0.3~0.5%，滑点多 0.15% 就归零。盈亏平衡的滑点是多少？
         不知道这个数就谈不上"实战"。

口径
    持有到 N 日收盘：ret = 上榜后N日 - gap - 成本
      · 上榜后N日 是相对 T 日收盘的累计涨幅（已核对：与 ret_t1 逐日相等）
      · gap 是 T 收盘 → T+1 开盘，买入点在 T+1 开盘，所以要扣掉
    日均贡献 = 单笔均值 / 持有天数（多笔重叠持仓时，这是唯一可比的量）

用法
    ./.venv/Scripts/python.exe scripts/19_diagnose_feasibility.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.labels.execution import ExecConfig, apply_limit_down_rule, build_exec_target

DATA = "data/processed/dataset_v1.parquet"
SCORE = "data/processed/forecast_oos.parquet"
OUT = Path("data/processed/feasibility_report.txt")
CACHE = Path("data/processed/feasibility_oos.parquet")

TRADING_DAYS = 242


def net_cost_pct(slip_buy=0.0015, slip_sell=0.0005, cfg=ExecConfig()) -> float:
    """一次完整买卖的成本（百分点），滑点可调。"""
    return round((cfg.commission * 2 + cfg.transfer * 2 + cfg.stamp
                  + slip_buy + slip_sell) * 100, 4)


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    sc = pd.read_parquet(SCORE)[["代码", "上榜日", "s_5pct"]]
    sc["上榜日"] = pd.to_datetime(sc["上榜日"])
    d = df.merge(sc, on=["代码", "上榜日"], how="inner")
    d = apply_limit_down_rule(build_exec_target(d, ExecConfig()), ExecConfig())
    return d.sort_values("上榜日").reset_index(drop=True)


def hold_return(d: pd.DataFrame, n: int) -> pd.Series:
    """T+1 开盘买 → T+N 收盘卖的毛收益（%）。n 为 1 时即日内。

    n=1 必须用 y_exec_ret_cons，不能用裸 intraday：
    低开样本里 20.2% 收盘跌停，跌停板上没有买盘，「收盘价卖出」不成立，
    要顺延到 T+2。用裸 intraday 会算出 +1.01%，修正后只有 +0.33%（差 3 倍）。
    n≥2 时持有跨越多日，单日跌停不构成卖不掉，直接用 上榜后N日 - gap。
    """
    if n == 1:
        return d["y_exec_ret_cons"]
    col = f"上榜后{n}日"
    if col not in d.columns:
        raise ValueError(f"缺列 {col}")
    return pd.to_numeric(d[col], errors="coerce") - d["gap"]


# --------------------------------------------------------------- A 持有期扫描
def scan_holding(d: pd.DataFrame, log: list) -> pd.DataFrame:
    log.append("\n=== A 持有期扫描：T+1 开盘买，持有到 T+N 收盘卖出 ===")
    log.append("（只统计 can_buy=1，即 T+1 开盘不是一字板、真能买进；成本按 0.352%）")
    log.append("T+1 一栏已处理「收盘跌停卖不掉 → 顺延 T+2」，其余栏无此问题")
    cost = net_cost_pct()
    rows = []
    buy = d[d["can_buy"] == 1]
    for n in (1, 2, 5, 10):
        r = hold_return(buy, n).dropna() - cost
        rows.append({
            "持有到": f"T+{n} 收盘", "笔数": len(r),
            "单笔均值%": round(float(r.mean()), 2),
            "单笔中位%": round(float(r.median()), 2),
            "胜率%": round(float((r > 0).mean() * 100), 1),
            "日均贡献%": round(float(r.mean()) / n, 3),
            "年化近似%": round(float(r.mean()) / n * TRADING_DAYS, 1),
        })
    t = pd.DataFrame(rows)
    log.append(t.to_string(index=False))
    log.append("全买（不看模型）就已经亏的话，模型只能在其上做修补，不能改变方向。")

    # 按模型分数分位 × 持有期
    log.append("\n按模型分数 5 分位（Q5 最高）拆开看单笔净收益%：")
    buy = buy.copy()
    buy["分位"] = buy.groupby("上榜日")["s_5pct"].rank(pct=True)
    buy["档"] = pd.cut(buy["分位"], [0, .2, .4, .6, .8, 1.0],
                       labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    rows = []
    for lab in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        sub = buy[buy["档"] == lab]
        rec = {"分数档": lab, "笔数": len(sub)}
        for n in (1, 2, 5, 10):
            rec[f"T+{n}"] = round(float((hold_return(sub, n) - cost).mean()), 2)
        rows.append(rec)
    log.append(pd.DataFrame(rows).to_string(index=False))
    return t


# ------------------------------------------------------- B 收益格子（能不能赚）
def grid_gap_score(d: pd.DataFrame, log: list, n: int) -> pd.DataFrame:
    log.append(f"\n=== B 收益格子：低开幅度 × 模型分数（持有到 T+{n}，净收益%）===")
    cost = net_cost_pct()
    buy = d[d["can_buy"] == 1].copy()
    buy["分位"] = buy.groupby("上榜日")["s_5pct"].rank(pct=True)
    buy["分数档"] = pd.cut(buy["分位"], [0, .5, .8, .95, 1.0],
                         labels=["后50%", "50-80%", "80-95%", "前5%"])
    buy["低开档"] = pd.cut(buy["gap"], [-99, -5, -3, -2, 0, 99],
                         labels=["≤-5%", "-5~-3%", "-3~-2%", "-2~0%", ">0%"])
    r = hold_return(buy, n) - cost
    buy = buy.assign(r=r)
    piv = buy.pivot_table(index="分数档", columns="低开档", values="r",
                          aggfunc="mean", observed=True).round(2)
    cnt = buy.pivot_table(index="分数档", columns="低开档", values="r",
                          aggfunc="size", observed=True)
    log.append(piv.to_string())
    log.append("\n对应样本数：")
    log.append(cnt.to_string())
    log.append("\n读法：找「样本数 ≥100 且均值为正」的格子；只有这种格子才谈得上实战。")
    return piv


# ------------------------------------------------------------ C 回撤归因
def drawdown_episodes(daily: pd.Series, top: int = 5) -> pd.DataFrame:
    """把净值曲线切成一段段「峰→谷→收回」，找出亏得最狠的几段。"""
    eq = (1 + daily).cumprod()
    peak = eq.cummax()
    dd = eq / peak - 1
    eps, in_dd, start = [], False, None
    for dt, v in dd.items():
        if v < 0 and not in_dd:
            in_dd, start = True, dt
        elif v >= 0 and in_dd:
            in_dd = False
            seg = dd.loc[start:dt]
            eps.append((start, seg.idxmin(), dt, float(seg.min())))
    if in_dd:
        seg = dd.loc[start:]
        eps.append((start, seg.idxmin(), None, float(seg.min())))
    t = pd.DataFrame(eps, columns=["开始", "最深", "收复", "最大回撤"])
    return t.sort_values("最大回撤").head(top)


def drawdown_attribution(d: pd.DataFrame, log: list, n: int) -> pd.Series:
    log.append(f"\n=== C 回撤归因：低开≤-2% + Top3 + 持有到 T+{n} ===")
    cost = net_cost_pct()
    buy = d[(d["can_buy"] == 1) & (d["gap"] <= -2)].copy()
    buy["rk"] = buy.groupby("上榜日")["s_5pct"].rank(ascending=False, method="first")
    pick = buy[buy["rk"] <= 3].copy()
    pick["r"] = hold_return(pick, n) - cost
    daily = (pick.groupby("上榜日")["r"].mean() / 100).sort_index()
    # 必须按「上榜日」补零，不能按 d.index（那是整数行号，会造出 17032 个空日）
    all_days = pd.Index(np.sort(d["上榜日"].unique()))
    daily = daily.reindex(all_days).fillna(0.0)

    eq = (1 + daily).cumprod()
    total, dd = float(eq.iloc[-1] - 1), float((eq / eq.cummax() - 1).min())
    sharpe = float(daily.mean() / daily.std() * np.sqrt(TRADING_DAYS)) if daily.std() > 0 else np.nan
    log.append(f"笔数 {len(pick):,} | 日均 {len(pick)/len(daily):.2f} 只 | "
               f"单笔均值 {pick['r'].mean():+.2f}% | 累计 {total*100:+.0f}%（复利）| "
               f"最大回撤 {dd*100:.0f}% | 夏普 {sharpe:.2f}")

    eps = drawdown_episodes(daily)
    log.append("\n最狠的几段回撤：")
    log.append(eps.to_string(index=False))

    # 这些回撤期间，市场层面有没有可识别的信号（只用当时已知的信息）
    log.append("\n回撤期间 vs 全期的市场状态（这些量在当天收盘就能算出来，不含未来信息）：")
    ctx = d.groupby("上榜日").agg(
        涨停家数=("y_limit", "sum"),
        上榜数=("代码", "size"),
        情绪=("f_mkt_heat", "mean"),
        连板高度=("p_zt_streak", "max"),
    )
    rows = []
    mask_all = ctx.index.to_series()
    rows.append({"区间": "全样本", "涨停家数": round(ctx["涨停家数"].mean(), 1),
                 "上榜数": round(ctx["上榜数"].mean(), 1),
                 "情绪": round(ctx["情绪"].mean(), 3),
                 "连板高度": round(ctx["连板高度"].mean(), 2)})
    for _, e in eps.iterrows():
        sub = ctx.loc[e["开始"]:e["最深"]]
        if sub.empty:
            continue
        rows.append({"区间": f"{e['开始'].date()}→{e['最深'].date()}",
                     "涨停家数": round(sub["涨停家数"].mean(), 1),
                     "上榜数": round(sub["上榜数"].mean(), 1),
                     "情绪": round(sub["情绪"].mean(), 3),
                     "连板高度": round(sub["连板高度"].mean(), 2)})
    log.append(pd.DataFrame(rows).to_string(index=False))
    log.append("如果回撤段的涨停家数/情绪明显低于全期，说明「市场没赚钱效应时别做」这条闸门有效。")
    del mask_all
    return daily


# ------------------------------------------------------- D 成本敏感性
def cost_sensitivity(d: pd.DataFrame, log: list, n: int):
    log.append(f"\n=== D 成本/滑点敏感性：低开≤-2% + Top3 + 持有到 T+{n} ===")
    buy = d[(d["can_buy"] == 1) & (d["gap"] <= -2)].copy()
    buy["rk"] = buy.groupby("上榜日")["s_5pct"].rank(ascending=False, method="first")
    pick = buy[buy["rk"] <= 3]
    gross = (hold_return(pick, n)).dropna()
    rows = []
    for sb in (0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005):
        cost = net_cost_pct(slip_buy=sb)
        net = gross - cost
        rows.append({"买入滑点%": round(sb * 100, 2), "总成本%": cost,
                     "单笔净收益%": round(float(net.mean()), 3),
                     "胜率%": round(float((net > 0).mean() * 100), 1),
                     "日均贡献%": round(float(net.mean()) / n, 3)})
    t = pd.DataFrame(rows)
    log.append(t.to_string(index=False))
    # 盈亏平衡滑点
    cfg = ExecConfig()
    fixed = (cfg.commission * 2 + cfg.transfer * 2 + cfg.stamp + cfg.slip_sell) * 100
    be = float(gross.mean()) - fixed
    log.append(f"\n盈亏平衡的买入滑点 ≈ {be:.3f}%（超过这个数就是白干）。"
               f"当前假设 {cfg.slip_buy*100:.2f}%。")
    log.append("参考：小盘股开盘集合竞价冲击成本常在 0.1~0.3%，留给你的安全垫就是这点。")


# ------------------------------------------------------------ E 分年稳定性
def by_year(d: pd.DataFrame, log: list, n: int):
    log.append(f"\n=== E 分年：低开≤-2% + Top3 + 持有到 T+{n} ===")
    cost = net_cost_pct()
    buy = d[(d["can_buy"] == 1) & (d["gap"] <= -2)].copy()
    buy["rk"] = buy.groupby("上榜日")["s_5pct"].rank(ascending=False, method="first")
    pick = buy[buy["rk"] <= 3].copy()
    pick["r"] = hold_return(pick, n) - cost
    pick["年"] = pick["上榜日"].dt.year
    t = pick.groupby("年").agg(
        笔数=("r", "size"), 单笔均值=("r", "mean"), 单笔中位=("r", "median"),
        胜率=("r", lambda s: (s > 0).mean() * 100),
    ).round(2)
    log.append(t.to_string())
    log.append("只要有一年大亏，实盘就得准备好那一年会放弃。")


def main():
    log = ["=== Step 19: 可行性三诊断（持有期 / 收益格子 / 回撤与成本）==="]
    d = load()
    log.append(f"样本 {len(d):,} | 交易日 {d['上榜日'].nunique()} | "
               f"可买 {int((d['can_buy']==1).sum()):,} | 成本基准 {net_cost_pct():.3f}%")
    log.append(f"日期范围 {d['上榜日'].min().date()} ~ {d['上榜日'].max().date()}")

    scan_holding(d, log)

    # 选一个中周期持有天数做深入：先用 5 日（一周），同时给 1 日对照
    best_n = 5
    grid_gap_score(d, log, best_n)
    daily = drawdown_attribution(d, log, best_n)
    cost_sensitivity(d, log, best_n)
    by_year(d, log, best_n)

    log.append("\n" + "=" * 60)
    log.append("附：持有到 T+1（日内）的同口径对照，方便和旧结论对比")
    grid_gap_score(d, log, 1)
    drawdown_attribution(d, log, 1)
    cost_sensitivity(d, log, 1)

    text = "\n".join(log)
    print(text)
    OUT.write_text(text, encoding="utf-8")
    daily.rename("ret").to_csv("data/processed/feasibility_daily.csv",
                               encoding="utf-8-sig")
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    main()
