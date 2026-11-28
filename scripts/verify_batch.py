"""批量验证：盘中封板的票，重建首封/末封时间的精度与炸板次数的偏差。

只测「东财首封时间晚于 9:31」的票 —— 竞价涨停的票 5 分钟线看不到，会污染统计。
"""
import baostock as bs
import pandas as pd
import numpy as np
from decimal import Decimal, ROUND_HALF_UP

DATE = "20261126"
DATE_DASH = "2026-11-26"
TOL = 0.005  # 半个最小变动单位，吸收 baostock 的浮点/取整误差


def limit_price(pre, ratio=1.10):
    return float((Decimal(str(pre)) * Decimal(str(ratio))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def idx_to_clock(idx):
    """bar 序号 -> bar 收盘时刻 HH:MM"""
    if idx < 24:
        m = 9 * 60 + 30 + (idx + 1) * 5
    else:
        m = 13 * 60 + (idx - 24 + 1) * 5
    return f"{m // 60:02d}:{m % 60:02d}"


def clock_to_idx(hhmmss):
    """东财时间 -> 所属 bar 序号。bar i 覆盖 [9:30+5i, 9:30+5(i+1))"""
    h, m, s = int(hhmmss[:2]), int(hhmmss[2:4]), int(hhmmss[4:6])
    t = h * 60 + m + s / 60.0
    if t < 11 * 60 + 31:
        return max(0, min(23, int((t - 570) // 5)))
    return 24 + max(0, min(23, int((t - 780) // 5)))


def fetch(code, freq, fields):
    rs = bs.query_history_k_data_plus(code, fields, DATE_DASH, DATE_DASH, freq, "3")
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields)


def rebuild(bars, lp):
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    high = pd.to_numeric(bars["high"], errors="coerce").to_numpy(dtype=float)
    seal = close >= lp - TOL
    touch = high >= lp - TOL
    n = len(seal)

    def segs_of(mask):
        out, i = [], 0
        while i < n:
            if mask[i]:
                j = i
                while j < n and mask[j]:
                    j += 1
                out.append((i, j - 1))
                i = j
            else:
                i += 1
        return out

    seal_segs = segs_of(seal)
    touch_segs = segs_of(touch)
    if not seal_segs:
        return dict(first=None, last=None, n_break=0, touch_segs=len(touch_segs), seal_segs=0)
    return dict(
        first=seal_segs[0][0],
        last=seal_segs[-1][0],
        n_break=len(seal_segs) - 1,
        touch_segs=len(touch_segs),
        seal_segs=len(seal_segs),
    )


def main():
    import akshare as ak
    pool = ak.stock_zt_pool_em(date=DATE)
    pool["代码"] = pool["代码"].astype(str)
    main_board = pool[pool["代码"].str.match(r"^(60[0135]|00[012])")].copy()
    # 只要盘中封板的：首封晚于 09:31
    target = main_board[main_board["首次封板时间"].astype(str) > "093100"]
    print(f"主板涨停 {len(main_board)} 只，其中盘中封板 {len(target)} 只\n")

    bs.login()
    rows = []
    for _, r in target.iterrows():
        code = r["代码"]
        bs_code = ("sh." if code.startswith("6") else "sz.") + code
        daily = fetch(bs_code, "d", "open,high,low,close,preclose")
        if daily.empty:
            continue
        pre = float(daily["preclose"].iloc[0])
        lp = limit_price(pre)
        o, c = float(daily["open"].iloc[0]), float(daily["close"].iloc[0])

        bars = fetch(bs_code, "5", "close,high")
        if len(bars) != 48:
            continue
        rec = rebuild(bars, lp)

        t_first, t_last = str(r["首次封板时间"]), str(r["最后封板时间"])
        tf_idx, tl_idx = clock_to_idx(t_first), clock_to_idx(t_last)
        err_first = (rec["first"] - tf_idx) * 5 if rec["first"] is not None else None
        err_last = (rec["last"] - tl_idx) * 5 if rec["last"] is not None else None
        hit_first = int(rec["first"] == tf_idx) if rec["first"] is not None else 0
        hit_last = int(rec["last"] == tl_idx) if rec["last"] is not None else 0

        rows.append(dict(
            代码=code, 名称=r["名称"], 涨停价=lp, 开盘=o, 收盘=c,
            竞价涨停=int(abs(o - lp) < 1e-6),
            东财首封=t_first, 重建首封=idx_to_clock(rec["first"]) if rec["first"] is not None else "-",
            首封误差分=err_first,
            东财末封=t_last, 重建末封=idx_to_clock(rec["last"]) if rec["last"] is not None else "-",
            末封误差分=err_last,
            东财炸板=int(r["炸板次数"]), 重建炸板=rec["n_break"],
            触板段数=rec["touch_segs"],
            首封命中=hit_first, 末封命中=hit_last,
        ))
    bs.logout()

    df = pd.DataFrame(rows)
    pd.set_option("display.unicode.east_asian_width", True)
    print(df[["代码", "名称", "东财首封", "重建首封", "首封误差分", "东财末封", "重建末封", "末封误差分",
              "东财炸板", "重建炸板", "触板段数"]].to_string(index=False))

    print("\n--- 统计 ---")
    print(f"样本数: {len(df)}")
    f = df["首封误差分"].dropna()
    l = df["末封误差分"].dropna()
    print(f"首封桶命中率(东财时间落在重建bar区间内): {df['首封命中'].mean()*100:.0f}%  ({df['首封命中'].sum()}/{len(df)})")
    print(f"末封桶命中率: {df['末封命中'].mean()*100:.0f}%  ({df['末封命中'].sum()}/{len(df)})")
    print(f"首封误差: 中位 {f.median():.0f} 分, |误差|≤5分占比 {(f.abs()<=5).mean()*100:.0f}%")
    print(f"末封误差: 中位 {l.median():.0f} 分, |误差|≤5分占比 {(l.abs()<=5).mean()*100:.0f}%")
    print(f"炸板次数: 东财合计 {df['东财炸板'].sum()}, 重建合计 {df['重建炸板'].sum()}, "
          f"完全一致 {(df['东财炸板']==df['重建炸板']).sum()}/{len(df)}")
    # 用触板段数-1 作为炸板上限估计
    print(f"若用「触板段数-1」估炸板: 合计 {(df['触板段数']-1).sum()}, "
          f"与东财差值 {((df['触板段数']-1) - df['东财炸板']).sum()}")

    df.to_csv("data/verify_batch.csv", index=False, encoding="utf-8-sig")
    print("\n已存 data/verify_batch.csv")


if __name__ == "__main__":
    main()
