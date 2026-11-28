"""双时点建议：14:40 盘中扫描 + 龙虎榜后确认。

为什么是两个时点，各自负责什么（这是数据定出来的，不是设计出来的）：

    14:40 ── 只能做「建观察池」，不能买。当天 66% 的上榜股此刻已封板买不到；
             能买到的那些，七年统计下来隔夜平均 -0.92%（扣成本 -1.27%）。
             它的价值是：提前挑出「今日封板的强势股」，明日低开就是买点。
    18:00 ── 龙虎榜公布，确认名单。此时才给出真正的下单参数：
             触发价（低于 T 收盘 N%）、股数、止损位。

关键规则来自实测（2020-2026，29,735 条）：
    T 日收盘封板 + T+1 低开 ≤3%  →  单笔 +0.53%，夏普 1.46（不加封板筛选是 +0.45%/1.40）
    T 日未封板   + T+1 低开 ≤3%  →  单笔 -0.13%

所以「T 日封板」是观察池的硬门槛，不是加分项。
"""
from __future__ import annotations

import pandas as pd

# 实测最优触发线：低开 ≤ -3%，日均 1.7 笔，单笔 +0.53%
DEFAULT_TRIGGER_PCT = -3.0
# 保守档：低开 ≤ -4%，笔数少一半，单笔略低但更挑
CONSERVATIVE_TRIGGER_PCT = -4.0
# 单笔往返成本（佣金+印花税+滑点），与 ExecConfig 一致
ROUND_TRIP_COST = 0.352


def tail_scan(minute_day: pd.DataFrame, preclose_map: dict[str, float],
              trade_date: str) -> pd.DataFrame:
    """14:40 时点扫描。输入当日全市场分钟线，输出观察池。

    参数
        minute_day: 当日分钟线，含 code/time/close，每只 48 根
        preclose_map: {6 位代码: 前收盘价}
        trade_date: 交易日字符串，仅用于记录

    返回列
        code, pct_1440, seal_1440, tail, amt_1440_yi, watch_level

    watch_level 的含义
        A 级 —— 14:40 已封板。明日低开才有机会，重点盯
        B 级 —— 14:40 涨 5~7% 且未封板。隔夜期望略正，但**大量不会上榜**，只作备选
        C 级 —— 其他，不关注
    """
    rows = []
    for code, g in minute_day.groupby("code", sort=False):
        g = g.sort_values("time").reset_index(drop=True)
        if len(g) < 44:
            continue
        pre = preclose_map.get(code)
        if not pre or pre <= 0:
            continue
        p1440 = float(g.at[43, "close"])
        pct = (p1440 / pre - 1) * 100
        # 只用 14:40 之前的成交额，避免未来函数
        amt = float(g.loc[:43, "amount"].sum()) / 1e8 if "amount" in g else float("nan")

        if pct >= 9.5:
            level = "A"
        elif 5.0 <= pct < 7.0:
            level = "B"
        else:
            level = "C"

        rows.append(dict(code=code, date=trade_date, pct_1440=round(pct, 2),
                         seal_1440=int(pct >= 9.5), amt_1440_yi=round(amt, 3),
                         watch_level=level))

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["watch_level", "amt_1440_yi"], ascending=[True, False]).reset_index(drop=True)


def post_lhb_plan(t_close: float, code: str, name: str = "",
                  trigger_pct: float = DEFAULT_TRIGGER_PCT,
                  budget: float = 10000.0) -> dict:
    """龙虎榜公布后，给出明日的条件单参数。

    逻辑：明日开盘跌幅达到 trigger_pct 才买，否则放弃。
    A 股 T+1，最早 T+2 卖出；这里假设当日收盘或次日开盘了结。
    """
    if t_close <= 0:
        raise ValueError("t_close 必须为正")
    trigger_price = round(t_close * (1 + trigger_pct / 100), 2)
    # 主板 10% 限制下，跌停价 = 前收 * 0.9，四舍五入到分
    limit_down = round(t_close * 0.9, 2)
    shares = int(budget / trigger_price // 100 * 100)
    return {
        "code": code,
        "name": name,
        "T收盘": round(t_close, 2),
        "触发价": trigger_price,
        "触发跌幅": trigger_pct,
        "跌停价": limit_down,
        "可买股数": shares,
        "预算": budget,
        "说明": ("开盘价 ≤ 触发价才买入；若开盘即跌停（一字跌停）则放弃，"
                 "因为跌停板上没有卖盘，你虽然能挂单但成交取决于排队，不能假设必成交。"),
    }


def expected_edge(n_picks: int, avg_gain: float = 0.53,
                  cost: float = ROUND_TRIP_COST) -> dict:
    """把回测数字翻译成单笔期望，避免被「累计收益」误导。"""
    return {
        "单笔毛收益%": avg_gain,
        "成本%": cost,
        "单笔净收益%": round(avg_gain - cost, 2),
        "若每日成交笔数": n_picks,
        "单日期望净收益%": round((avg_gain - cost) * n_picks, 2),
    }
