"""用 baostock 5 分钟线重建封板字段，与东财涨停池口径对比。

验证目标：判断"能不能用自己的数据源形成历史数据库"。
"""
from decimal import Decimal, ROUND_HALF_UP

import baostock as bs
import numpy as np
import pandas as pd

# 东财涨停池 2026-11-26 的真值（人工抄录，作为对照基准）
TRUTH = {
    "sz.002713": dict(name="东易日盛", first="092500", last="101006", n_break=3, lianban=1),
    "sh.600814": dict(name="杭州解百", first="092501", last="145516", n_break=8, lianban=4),
    "sz.002651": dict(name="利君股份", first="092500", last="092500", n_break=0, lianban=3),
    "sz.002197": dict(name="证通电子", first="092500", last="094218", n_break=1, lianban=2),
}
DATE = "2026-11-26"


def limit_price(preclose: float, ratio: float = 1.10) -> float:
    px = Decimal(str(preclose)) * Decimal(str(ratio))
    return float(px.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def fetch(code: str, freq: str, fields: str) -> pd.DataFrame:
    rs = bs.query_history_k_data_plus(
        code, fields, start_date=DATE, end_date=DATE, frequency=freq, adjustflag="3"
    )
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields)


def rebuild(bars: pd.DataFrame, lp: float) -> dict:
    """bars: 当日 5 分钟线，48 根。lp: 涨停价"""
    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    zt = close >= lp - 1e-6
    n = len(zt)

    base = dict(n_bars=n, is_zt=int(zt.any()), lp=lp)
    if not zt.any():
        return {**base, "first_idx": None, "last_idx": None, "n_break": 0, "seal_ratio": 0.0}

    # 切出所有连续涨停段 [start, end]
    segs, i = [], 0
    while i < n:
        if zt[i]:
            j = i
            while j < n and zt[j]:
                j += 1
            segs.append((i, j - 1))
            i = j
        else:
            i += 1

    first = segs[0][0]
    last_seg_start = segs[-1][0]

    return {
        **base,
        "first_idx": first,
        "last_idx": last_seg_start,
        "n_break": len(segs) - 1,
        "seal_ratio": round((n - last_seg_start) / n, 3),
    }


def bar_clock(idx: int) -> str:
    """bar 序号 -> 该 bar 的时间区间（bar 的收盘时刻）"""
    if idx < 24:
        minutes = 9 * 60 + 30 + (idx + 1) * 5
    else:
        minutes = 13 * 60 + (idx - 24 + 1) * 5
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def main():
    lg = bs.login()
    print(f"baostock login: {lg.error_code} {lg.error_msg}\n")

    header = f"{'代码':<10}{'名称':<8}{'口径':<14}{'首封':<10}{'末封':<10}{'炸板':<6}{'bar数':<6}"
    print(header)
    print("-" * 72)

    rows = []
    for code, t in TRUTH.items():
        daily = fetch(code, "d", "date,open,high,low,close,preclose")
        if daily.empty:
            print(f"{code} 日线为空")
            continue
        preclose = float(daily["preclose"].iloc[0])
        lp = limit_price(preclose)
        o, h, l, c = (float(daily[k].iloc[0]) for k in ("open", "high", "low", "close"))

        bars = fetch(code, "5", "date,time,open,high,low,close,volume,amount")
        if bars.empty:
            print(f"{code} 分钟线为空")
            continue

        r = rebuild(bars, lp)

        # 东财口径
        print(f"{code:<10}{t['name']:<8}{'东财':<14}{t['first']:<10}{t['last']:<10}{t['n_break']:<6}{'-':<6}")
        rec_first = bar_clock(r["first_idx"]) if r["first_idx"] is not None else "未涨停"
        rec_last = bar_clock(r["last_idx"]) if r["last_idx"] is not None else "未涨停"
        print(f"{'':<10}{'':<8}{'重建':<14}{rec_first:<10}{rec_last:<10}{r['n_break']:<6}{r['n_bars']:<6}")

        # 板型
        if abs(o - lp) < 1e-6 and abs(c - lp) < 1e-6:
            btype = "一字板" if abs(l - lp) < 1e-6 else "T字板"
        elif abs(c - lp) < 1e-6:
            btype = "换手板"
        else:
            btype = "未涨停"
        print(f"{'':<10}{'':<8}{'涨停价':<14}{lp:<10.2f}{'板型':<10}{btype}")
        print("-" * 72)

        rows.append(dict(code=code, name=t["name"], truth_first=t["first"], truth_last=t["last"],
                         truth_break=t["n_break"], rec_first=rec_first, rec_last=rec_last,
                         rec_break=r["n_break"], btype=btype, seal_ratio=r["seal_ratio"]))

    bs.logout()

    df = pd.DataFrame(rows)
    df.to_csv("data/recon_vs_truth.csv", index=False, encoding="utf-8-sig")
    print(f"\n明细已存 data/recon_vs_truth.csv")


if __name__ == "__main__":
    main()
