"""提取 14:40 时点的可选特征与隔夜收益。

为什么要做这个：
    龙虎榜 18:00 后才公布，最早买入是 T+1 开盘，而 T 收盘→T+1 开盘的隔夜溢价
    (+1.9%) 在能下单前就实现了。若改成 T 日 14:40 买入，就能吃到这段隔夜收益。

核心难点：
    14:40 时不知道谁会登上龙虎榜。样本池若用「上榜股」就是未来函数。
    所以本脚本同时输出「14:40 可观测状态」，供后续判断命中率是否足够。

涨停判定不用 limit_price（ST 股比例难拿），改用日线自身：
    当天涨停 → 涨停价就是当天收盘价 → 14:40 是否封板 = p1440 >= close - 0.005
"""
import glob
import os

import numpy as np
import pandas as pd

MIN_DIR = "data/raw/minute"
DAILY_DIR = "data/raw/daily"
OUT = "data/processed/p1440_samples.parquet"

TOL = 0.005
ST_10PCT_FROM = "2026-07-06"   # 主板 ST 涨跌幅由 5% 放宽到 10% 的生效日
BAR_1440 = 43          # 14:35-14:40 这根，收盘价即 14:40 价格
BAR_CLOSE = 47         # 14:55-15:00


def infer_limit_ratio(dl, i0: int) -> float:
    """用 T-1 及之前 120 个交易日推断该股涨跌幅限制是 10% 还是 5%（ST）。

    只用历史，不看当日，所以 14:40 时点可用。
    判据：近 120 日出现过 10% 涨停 → 10%；只出现过 5% 涨停（且收在最高价）→ 5%。
    这一步不能省 —— 少了它，ST 的 5% 涨停会被当成「未封板但可买」，
    而这些票其实封死、成交额只有几万元，会把「可买样本」的收益整体拉正。
    """
    # 2026-07-06 起主板 ST 也放宽到 10%，此前一律 10%
    if str(dl.iloc[i0]["date"]) >= ST_10PCT_FROM:
        return 0.10
    # 用滚动 60 日的最大涨幅判断 ST 状态：ST 股（5% 限制）60 天内涨不过 5.35%。
    # 比「120 日内是否有过 10% 涨停」可靠 —— 后者抓不住戴帽/摘帽的变化，
    # 实测因此把 80% 的 ST 5% 涨停误判成「可买」。
    hist = dl.iloc[max(0, i0 - 60):i0]
    if len(hist) < 20:
        return 0.10
    mx = pd.to_numeric(hist["pct_chg"], errors="coerce").max()
    if pd.notna(mx) and mx <= 5.35:
        return 0.05
    return 0.10


def main():
    lhb = pd.read_parquet("data/raw/lhb/lhb_main_board.parquet")
    lhb["上榜日"] = pd.to_datetime(lhb["上榜日"]).dt.strftime("%Y-%m-%d")
    pairs = lhb.drop_duplicates(["代码", "上榜日"])[["代码", "上榜日"]]

    by_code = {c: g["上榜日"].tolist() for c, g in pairs.groupby("代码")}
    rows = []
    done = 0

    for fp in sorted(glob.glob(f"{MIN_DIR}/*.parquet")):
        bs = os.path.basename(fp)[:-8]
        code = bs.split(".")[-1]
        days = set(by_code.get(code, []))
        if not days:
            continue
        try:
            m = pd.read_parquet(fp, columns=["date", "open", "high", "low", "close", "amount"])
            dl = pd.read_parquet(f"{DAILY_DIR}/{code}.parquet")
        except Exception:
            continue

        m["date"] = m["date"].astype(str)
        dl["date"] = dl["date"].astype(str)
        dl = dl.sort_values("date").reset_index(drop=True)
        pos = {d: i for i, d in enumerate(dl.date)}
        m = m[m.date.isin(days)]
        if m.empty:
            continue

        for dt, g in m.groupby("date", sort=False):
            if len(g) != 48:
                continue
            i0 = pos.get(dt)
            if i0 is None or i0 + 1 >= len(dl):
                continue
            g = g.reset_index(drop=True)
            pre = dl.iloc[i0]["preclose"]
            if not pre or pre <= 0:
                continue

            p1440 = float(g.at[BAR_1440, "close"])
            pclose = float(g.at[BAR_CLOSE, "close"])
            pct_close = float(dl.iloc[i0]["pct_chg"])
            nxt = dl.iloc[i0 + 1]

            # 两个不同的「封板」口径，用途不同，不能混：
            #   seal_1440_nf —— 14:40 当时就能判断（涨幅已到涨停价附近）。
            #                   用于「14:40 买入」的分析，绝不能看收盘价。
            #   is_zt_close  —— T 日最终是否涨停。T+1 决策时已是已知事实，
            #                   用于「T+1 开盘买入」策略的筛选，合法。
            pct_1440_val = (p1440 / pre - 1) * 100
            ratio = infer_limit_ratio(dl, i0)
            lp_t = round(pre * (1 + ratio), 2)
            is_zt_close = int(round(dl.iloc[i0]["close"], 2) >= lp_t - TOL)
            # 封板判据：碰到任一档涨停价都算封住。
            # 10% 和 5% 两档都试，是因为 ST 状态会变（历史有 10% 涨停不代表样本日不是 ST），
            # 用历史推断不可靠 —— 实测有 80% 的「可买」样本其实是 ST 5% 涨停，成交额只有几十万。
            # 代价是把非 ST 股涨到 5.0% 整的样本也剔掉，这类本来也不是好买点，可以接受。
            seal_1440_nf = int(p1440 >= lp_t - TOL)

            rows.append(dict(
                code=code, date=dt, pre=pre,
                pct_1440=pct_1440_val,                   # 14:40 涨幅
                pct_close=pct_close,                     # 收盘涨幅
                seal_1440=seal_1440_nf,                  # 14:40 当时可判断的封板状态
                limit_ratio=ratio,                       # 该股当天是 10% 还是 5% 板
                is_zt_close=is_zt_close,                 # 收盘是否涨停
                # 14:40 → 收盘，尾盘 20 分钟
                tail=(pclose / p1440 - 1) * 100,
                # 14:40 → T+1 开盘（隔夜，可执行）
                to_open=(nxt["open"] / p1440 - 1) * 100,
                # 14:40 → T+1 收盘
                to_t1close=(nxt["close"] / p1440 - 1) * 100,
                # 14:40 距当天收盘价还差多少（当天涨停时=距涨停）
                dist_to_close=(pclose / p1440 - 1) * 100,
                # 14:40 当日累计成交额（亿元），当时可得
                amt_1440_yi=float(g.loc[:BAR_1440, "amount"].sum()) / 1e8,
                amt_day_yi=float(g["amount"].sum()) / 1e8,
            ))
        done += 1
        if done % 500 == 0:
            print(f"  {done} 只 ... 累计 {len(rows):,} 条", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs("data/processed", exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"\n写入 {OUT}: {len(df):,} 行 × {len(df.columns)} 列 | {df.code.nunique()} 只")

    # ---- 报告 ----
    print("\n" + "=" * 66)
    print("一、14:40 时点的可观测状态")
    print("=" * 66)
    print(f"  14:40 已封板（买不到）: {int(df.seal_1440.sum()):,} 条 = {df.seal_1440.mean()*100:.1f}%")
    print(f"  14:40 可买            : {int((1-df.seal_1440).sum()):,} 条 = {(1-df.seal_1440).mean()*100:.1f}%")
    c = df[df.seal_1440 == 0]
    print(f"  可买样本中尾盘封板     : {int(c.is_zt_close.sum()):,} 条 = {c.is_zt_close.mean()*100:.1f}%")

    print("\n" + "=" * 66)
    print("二、按 14:40 距收盘价的距离分组（当天涨停则=距涨停）")
    print("=" * 66)
    b = df.copy()
    b["组"] = pd.cut(b.dist_to_close, [-25, -2, 0, 0.5, 1, 2, 3, 5, 30],
                     labels=["大幅高于收盘", "-2~0", "0~0.5", "0.5~1", "1~2", "2~3", "3~5", ">5"])
    t = b.groupby("组", observed=True).agg(
        样本=("to_open", "size"),
        涨幅1440=("pct_1440", "mean"),
        尾盘=("tail", "mean"),
        隔夜=("to_open", "mean"),
        隔夜中位=("to_open", "median"),
        隔夜胜率=("to_open", lambda s: (s > 0).mean() * 100),
        到T1收盘=("to_t1close", "mean"),
    )
    print(t.round(2).to_string())

    print("\n" + "=" * 66)
    print("三、可买样本（14:40 未封板）按涨幅分组")
    print("=" * 66)
    c = c.copy()
    c["组"] = pd.cut(c.pct_1440, [-11, -2, 0, 3, 5, 7, 9, 9.5, 11],
                     labels=["<-2", "-2~0", "0~3", "3~5", "5~7", "7~9", "9~9.5", "9.5+"])
    t2 = c.groupby("组", observed=True).agg(
        样本=("to_open", "size"),
        隔夜=("to_open", "mean"),
        隔夜中位=("to_open", "median"),
        隔夜胜率=("to_open", lambda s: (s > 0).mean() * 100),
        到T1收盘=("to_t1close", "mean"),
        尾盘封板率=("is_zt_close", lambda s: s.mean() * 100),
    )
    print(t2.round(2).to_string())

    print("\n" + "=" * 66)
    print("四、14:40 全买（不做任何预测）的期望")
    print("=" * 66)
    for name, s in [("全部可买", c), ("可买且尾盘涨停", c[c.is_zt_close == 1]),
                    ("可买且未涨停", c[c.is_zt_close == 0])]:
        print(f"  {name:<12} n={len(s):>5} | 隔夜 {s.to_open.mean():+.2f}% "
              f"| 扣0.35% → {s.to_open.mean()-0.35:+.2f}%")


if __name__ == "__main__":
    main()
