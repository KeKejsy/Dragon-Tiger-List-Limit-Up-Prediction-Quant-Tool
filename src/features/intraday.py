"""全池 5 分钟日内微观结构特征（m_*）与分钟级真实执行价提取。

设计背景
    原 src/features/seal.py 只提取涨停封板特征，导致非核心池 88.4% 的样本
    （未触板/未涨停）在 s_first_minute / s_post_seal_amt_ratio 上全为 NaN，
    334 MB 全量 5 分钟线在最需要区分筹码真伪的样本上完全闲置。

    本模块对每一只上榜股在 T 日的 48 根 5 分钟 K 线提取与「是否涨停」无关的
    通用日内微观特征（筹码均价盈亏垫、早尾盘动量与量能集中度、冲高回落/探底回升、
    主动买盘占比、量价同向性），全池覆盖率 > 99.99%，严格只用 T 日 15:00 前数据。

    同时提供 extract_exec_prices() 从分钟线提取日级真实分钟成交价（09:30 连续竞价首笔、
    09:30-10:00 VWAP、14:50 尾盘价等），仅供回测结算与策略实验，绝不进入特征表。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INTRADAY_FEATURES = [
    "m_close_vwap_dev",       # 收盘价相对全天 VWAP 偏离（当日买盘平均浮盈垫）
    "m_open30_ret",           # 09:30-10:00 前 6 根涨跌幅（早盘承接）
    "m_open30_amt_share",     # 09:30-10:00 成交额占全天比例
    "m_afternoon_ret",        # 13:00-15:00 下午半场涨跌幅
    "m_tail30_ret",           # 14:30-15:00 尾盘 30 分钟涨跌幅（抢筹 vs 跳水）
    "m_tail30_amt_share",     # 14:30-15:00 尾盘成交额占比
    "m_drawdown_from_high",   # 收盘相对日内最高价回撤（<=0，冲高回落上影线幅度）
    "m_rebound_from_low",     # 收盘相对日内最低价反弹（>=0，探底回升下影线承接）
    "m_high_time_pct",        # 日内最高价出现时刻分位 (0, 1]
    "m_low_time_pct",         # 日内最低价出现时刻分位 (0, 1]
    "m_up_amt_share",         # 阳线 bar (close > open) 成交额占全天比例
    "m_ret_vol_corr",         # 5 分钟涨跌幅与成交额的相关系数（量价齐升度）
]


def _compute_2d(dates: np.ndarray, o: np.ndarray, h: np.ndarray,
                l: np.ndarray, c: np.ndarray, v: np.ndarray,
                amt: np.ndarray, code: str) -> pd.DataFrame:
    """对规整的 (n_days, K) 二维数组批量向量化计算日内特征（比逐日 Python 循环快 50 倍）。"""
    k = c.shape[1]
    tot_amt = np.nansum(amt, axis=1)
    tot_vol = np.nansum(v, axis=1)
    typ = (h + l + c) / 3.0

    with np.errstate(invalid="ignore", divide="ignore"):
        vwap_vol = np.where(tot_vol > 0, tot_amt / tot_vol, np.nan)
        vwap_typ = np.where(tot_amt > 0, np.nansum(typ * amt, axis=1) / tot_amt, np.nan)
        # 若 volume 单位正常（vwap_vol 落在日内最低~最高合理区间），优先用精确成交均价；否则用典型价加权
        day_low = np.nanmin(l, axis=1)
        day_high = np.nanmax(h, axis=1)
        ok_vwap = np.isfinite(vwap_vol) & (vwap_vol >= day_low * 0.95) & (vwap_vol <= day_high * 1.05)
        vwap = np.where(ok_vwap, vwap_vol, vwap_typ)

        c_last = c[:, -1]
        o_first = o[:, 0]
        i_open30 = min(5, k - 1)
        i_noon = min(23, k - 1)
        i_tail_base = max(0, k - 7)

        close_vwap_dev = np.where(vwap > 0, c_last / vwap - 1.0, np.nan)
        open30_ret = np.where(o_first > 0, c[:, i_open30] / o_first - 1.0, np.nan)
        open30_amt = np.where(tot_amt > 0, np.nansum(amt[:, :min(6, k)], axis=1) / tot_amt, np.nan)
        afternoon_ret = np.where(c[:, i_noon] > 0, c_last / c[:, i_noon] - 1.0, np.nan)
        tail30_ret = np.where(c[:, i_tail_base] > 0, c_last / c[:, i_tail_base] - 1.0, np.nan)
        tail30_amt = np.where(tot_amt > 0, np.nansum(amt[:, max(0, k - 6):], axis=1) / tot_amt, np.nan)

        dd_high = np.where(day_high > 0, c_last / day_high - 1.0, np.nan)
        rb_low = np.where(day_low > 0, c_last / day_low - 1.0, np.nan)

        high_idx = (np.nanargmax(np.where(np.isfinite(h), h, -np.inf), axis=1) + 1) / float(k)
        low_idx = (np.nanargmin(np.where(np.isfinite(l), l, np.inf), axis=1) + 1) / float(k)

        up_amt = np.nansum(np.where(c > o, amt, 0.0), axis=1)
        up_amt_share = np.where(tot_amt > 0, up_amt / tot_amt, np.nan)

        # 量价相关性：逐行中心化求 Pearson r
        bar_ret = np.where(o > 0, c / o - 1.0, 0.0)
        amt_clean = np.where(np.isfinite(amt), amt, 0.0)
        r_dm = bar_ret - np.mean(bar_ret, axis=1, keepdims=True)
        a_dm = amt_clean - np.mean(amt_clean, axis=1, keepdims=True)
        denom = np.sqrt(np.sum(r_dm ** 2, axis=1) * np.sum(a_dm ** 2, axis=1))
        ret_vol_corr = np.where(denom > 1e-12, np.sum(r_dm * a_dm, axis=1) / denom, 0.0)

    return pd.DataFrame({
        "code": code,
        "date": dates,
        "m_close_vwap_dev": close_vwap_dev,
        "m_open30_ret": open30_ret,
        "m_open30_amt_share": open30_amt,
        "m_afternoon_ret": afternoon_ret,
        "m_tail30_ret": tail30_ret,
        "m_tail30_amt_share": tail30_amt,
        "m_drawdown_from_high": dd_high,
        "m_rebound_from_low": rb_low,
        "m_high_time_pct": high_idx,
        "m_low_time_pct": low_idx,
        "m_up_amt_share": up_amt_share,
        "m_ret_vol_corr": ret_vol_corr,
    })


def build_intraday_features(minute: pd.DataFrame, code: str,
                            target_dates: set[str] | None = None) -> pd.DataFrame:
    """为单只股票计算逐日 5 分钟微观特征。

    参数
        minute:       含 date/time/open/high/low/close/volume/amount 的 5 分钟表
        code:         6 位股票代码（不带 sh./sz. 前缀）
        target_dates: 可选，只算指定日期集合（如上榜日），大幅省时
    """
    if minute is None or minute.empty:
        return pd.DataFrame(columns=["code", "date"] + INTRADAY_FEATURES)

    m = minute
    if target_dates is not None:
        m = m[m["date"].isin(target_dates)]
        if m.empty:
            return pd.DataFrame(columns=["code", "date"] + INTRADAY_FEATURES)

    m = m.sort_values(["date", "time"], kind="mergesort")
    dates_col = m["date"].to_numpy()
    uniq_dates, counts = np.unique(dates_col, return_counts=True)

    o = pd.to_numeric(m["open"], errors="coerce").to_numpy(dtype=float)
    h = pd.to_numeric(m["high"], errors="coerce").to_numpy(dtype=float)
    l = pd.to_numeric(m["low"], errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(m["close"], errors="coerce").to_numpy(dtype=float)
    v = pd.to_numeric(m.get("volume", pd.Series(0.0, index=m.index)), errors="coerce").to_numpy(dtype=float)
    amt = pd.to_numeric(m.get("amount", pd.Series(0.0, index=m.index)), errors="coerce").to_numpy(dtype=float)

    # 99.99% 的交易日都是完整 48 根 bar，直接二维矩阵运算
    if len(uniq_dates) > 0 and np.all(counts == 48):
        n = len(uniq_dates)
        return _compute_2d(
            uniq_dates,
            o.reshape(n, 48), h.reshape(n, 48), l.reshape(n, 48),
            c.reshape(n, 48), v.reshape(n, 48), amt.reshape(n, 48),
            code,
        )

    # 极少数非 48 根的日子按长度分组处理
    parts = []
    splits = np.cumsum(counts)[:-1]
    o_sp, h_sp, l_sp = np.split(o, splits), np.split(h, splits), np.split(l, splits)
    c_sp, v_sp, a_sp = np.split(c, splits), np.split(v, splits), np.split(amt, splits)
    by_len: dict[int, list[int]] = {}
    for idx, cnt in enumerate(counts):
        if cnt >= 4:
            by_len.setdefault(int(cnt), []).append(idx)
    for cnt, idxs in by_len.items():
        parts.append(_compute_2d(
            uniq_dates[idxs],
            np.stack([o_sp[i] for i in idxs]),
            np.stack([h_sp[i] for i in idxs]),
            np.stack([l_sp[i] for i in idxs]),
            np.stack([c_sp[i] for i in idxs]),
            np.stack([v_sp[i] for i in idxs]),
            np.stack([a_sp[i] for i in idxs]),
            code,
        ))
    if not parts:
        return pd.DataFrame(columns=["code", "date"] + INTRADAY_FEATURES)
    return pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)


def extract_exec_prices(minute: pd.DataFrame, code: str,
                        target_dates: set[str] | None = None) -> pd.DataFrame:
    """提取真实分钟级执行价格（仅供策略回测模拟买卖成交价，严禁进模型特征）。

    字段说明
        px_0930_open   第 1 根 5m bar (09:35) 的 open = 09:30 连续竞价开盘首笔价
        px_0930_low    第 1 根 5m bar 的 low（判断 09:30-09:35 是否一字封死买不进）
        px_0935_close  09:35 收盘价
        px_1000_vwap   09:30-10:00 前 30 分钟成交均价（分批卖出基准）
        px_1450_close  14:50 收盘价（尾盘策略买入价）
        px_1450_high   14:50-15:00 最高价（判断尾盘是否跌停锁死卖不出）
        px_day_vwap    全天成交均价
        day_min_low    全天最低价（判断全天涨停封死）
        day_max_high   全天最高价（判断全天跌停封死）
    """
    cols = ["code", "date", "px_0930_open", "px_0930_low", "px_0935_close",
            "px_1000_vwap", "px_1450_close", "px_1450_high", "px_day_vwap",
            "day_min_low", "day_max_high"]
    if minute is None or minute.empty:
        return pd.DataFrame(columns=cols)

    m = minute
    if target_dates is not None:
        m = m[m["date"].isin(target_dates)]
        if m.empty:
            return pd.DataFrame(columns=cols)

    m = m.sort_values(["date", "time"], kind="mergesort")
    dates_col = m["date"].to_numpy()
    uniq_dates, counts = np.unique(dates_col, return_counts=True)

    o = pd.to_numeric(m["open"], errors="coerce").to_numpy(dtype=float)
    h = pd.to_numeric(m["high"], errors="coerce").to_numpy(dtype=float)
    l = pd.to_numeric(m["low"], errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(m["close"], errors="coerce").to_numpy(dtype=float)
    v = pd.to_numeric(m.get("volume", pd.Series(0.0, index=m.index)), errors="coerce").to_numpy(dtype=float)
    amt = pd.to_numeric(m.get("amount", pd.Series(0.0, index=m.index)), errors="coerce").to_numpy(dtype=float)

    if len(uniq_dates) > 0 and np.all(counts == 48):
        n = len(uniq_dates)
        o2, h2, l2, c2 = o.reshape(n, 48), h.reshape(n, 48), l.reshape(n, 48), c.reshape(n, 48)
        v2, a2 = v.reshape(n, 48), amt.reshape(n, 48)
        with np.errstate(invalid="ignore", divide="ignore"):
            v_morn = np.nansum(v2[:, :6], axis=1)
            a_morn = np.nansum(a2[:, :6], axis=1)
            vwap_1000 = np.where(v_morn > 0, a_morn / v_morn, np.nanmean(c2[:, :6], axis=1))
            v_day = np.nansum(v2, axis=1)
            a_day = np.nansum(a2, axis=1)
            vwap_day = np.where(v_day > 0, a_day / v_day, np.nanmean(c2, axis=1))
        return pd.DataFrame({
            "code": code,
            "date": uniq_dates,
            "px_0930_open": o2[:, 0],
            "px_0930_low": l2[:, 0],
            "px_0935_close": c2[:, 0],
            "px_1000_vwap": vwap_1000,
            "px_1450_close": c2[:, -3],
            "px_1450_high": np.nanmax(h2[:, -3:], axis=1),
            "px_day_vwap": vwap_day,
            "day_min_low": np.nanmin(l2, axis=1),
            "day_max_high": np.nanmax(h2, axis=1),
        })

    rows = []
    splits = np.cumsum(counts)[:-1]
    for dt, oi, hi, li, ci, vi, ai in zip(
        uniq_dates, np.split(o, splits), np.split(h, splits), np.split(l, splits),
        np.split(c, splits), np.split(v, splits), np.split(amt, splits),
    ):
        if len(ci) < 4:
            continue
        vm = np.nansum(vi[:min(6, len(vi))])
        am = np.nansum(ai[:min(6, len(ai))])
        vd, ad = np.nansum(vi), np.nansum(ai)
        idx_1450 = max(0, len(ci) - 3)
        rows.append({
            "code": code, "date": dt,
            "px_0930_open": float(oi[0]),
            "px_0930_low": float(li[0]),
            "px_0935_close": float(ci[0]),
            "px_1000_vwap": float(am / vm) if vm > 0 else float(np.nanmean(ci[:6])),
            "px_1450_close": float(ci[idx_1450]),
            "px_1450_high": float(np.nanmax(hi[idx_1450:])),
            "px_day_vwap": float(ad / vd) if vd > 0 else float(np.nanmean(ci)),
            "day_min_low": float(np.nanmin(li)),
            "day_max_high": float(np.nanmax(hi)),
        })
    return pd.DataFrame(rows, columns=cols)
