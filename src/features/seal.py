"""封板行为特征：从 5 分钟线反推 T 日的封板过程。

口径说明（都是实测校准过的，见 README「5 分钟线重建精度」）
1. 涨停价用 `limit_price()` 算，价格比较容差 **0.005**（半个最小变动单位）。
   用 1e-6 会被 baostock 的取整误差打断，实测命中率从 98% 掉到 15%。
2. 「封板」判定用 bar 的 **close >= 涨停价**；「触板」用 high >= 涨停价。
3. 段数 - 1 = 炸板次数。5 分钟粒度会低估（5 分钟内炸开又回封看不见），
   但与东财口径的一致率只有 33%，所以这个字段只当参考，主力特征用下面三个。
4. 竞价涨停在 5 分钟线上看不见（第一根 bar 是 9:35），
   用「第一根 bar 的 open >= 涨停价」作为代理，会漏掉 9:25-9:35 之间的炸板。
5. 封单额拿不到（5 分钟线只有成交没有挂单），用「首封之后的成交额占比」做代理。
   逻辑：封成铁板后几乎没量，封单薄的一直在漏。它与封单额负相关，且更难被操纵。
"""
import numpy as np
import pandas as pd

SEAL_TOL = 0.005
BARS_PER_DAY = 48


def rebuild_seal(bars: pd.DataFrame, lp: float, tol: float = SEAL_TOL) -> dict:
    """从单日 5 分钟线重建封板过程。

    参数
        bars: 当日 bar，按时间升序，需含 open/high/low/close/amount
        lp:   当日涨停价
    返回
        封板特征字典
    """
    n = len(bars)
    empty = dict(
        n_bars=n, is_zt=0, is_auction_limit=0, first_idx=None, first_minute=None,
        last_idx=None, n_break=0, seal_ratio=0.0, seal_secs=0,
        touched=0, n_touch_segs=0, post_seal_amt_ratio=np.nan,
        close_dist_to_limit=np.nan,
    )
    if n == 0 or lp is None or not np.isfinite(lp):
        return empty

    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    high = pd.to_numeric(bars["high"], errors="coerce").to_numpy(dtype=float)
    open_ = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
    amt = pd.to_numeric(bars.get("amount", pd.Series(np.nan, index=bars.index)),
                        errors="coerce").to_numpy(dtype=float)

    sealed = close >= lp - tol
    touched_bar = high >= lp - tol
    out = dict(empty)
    out["touched"] = int(touched_bar.any())
    out["n_bars"] = n
    out["close_dist_to_limit"] = round(float(close[-1] / lp - 1), 6) if n else np.nan
    out["n_touch_segs"] = _count_segments(touched_bar)
    out["is_auction_limit"] = int(bool(n and open_[0] >= lp - tol))

    if not sealed.any():
        # 全天没封住，但可能触过板（炸板未回封）
        return out

    idx = np.arange(n)
    seg_id = _segment_ids(sealed)
    seg_starts = [int(idx[(seg_id == k) & sealed][0]) for k in np.unique(seg_id[sealed])]

    first = seg_starts[0]
    last = seg_starts[-1]
    out.update(
        is_zt=1,
        first_idx=first,
        first_minute=_bar_minute(first),
        last_idx=last,
        n_break=len(seg_starts) - 1,
        seal_ratio=round((n - last) / n, 4),
        seal_secs=int((n - last) * 300),
    )
    # 首封之后的成交额占全天比例（封单薄则一直有量）
    total_amt = np.nansum(amt)
    if np.isfinite(total_amt) and total_amt > 0:
        out["post_seal_amt_ratio"] = round(float(np.nansum(amt[first:]) / total_amt), 4)
    return out


def _segment_ids(flags: np.ndarray) -> np.ndarray:
    """连续相同布尔值分组编号。"""
    return np.concatenate(([0], np.cumsum(flags[1:] != flags[:-1])))


def _count_segments(flags: np.ndarray) -> int:
    if not flags.any():
        return 0
    return int(len(np.unique(_segment_ids(flags)[flags])))


def _bar_minute(idx: int) -> int:
    """bar 序号 → 距离 9:30 的分钟数（bar 结束时间）。第 0 根 = 9:35 = 5。"""
    return (idx + 1) * 5


def build_seal_features(
    minute: pd.DataFrame,
    daily: pd.DataFrame,
    code: str,
) -> pd.DataFrame:
    """为一只股票的所有上榜日生成封板特征。

    参数
        minute: 该股票的 5 分钟线（含 date/time/open/high/low/close/amount）
        daily:  该股票的日线（含 date/preclose），用来取当日涨停价
    返回
        每行一个上榜日
    """
    from src.labels.limit_price import limit_price

    if minute.empty or daily.empty:
        return pd.DataFrame()

    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    lp_map = {}
    for dt, pre in zip(d["date"], pd.to_numeric(d["preclose"], errors="coerce")):
        if pd.notna(pre):
            try:
                lp_map[dt] = limit_price(float(pre), code, False, pd.Timestamp(dt).date())
            except Exception:
                continue

    m = minute.copy()
    m["date"] = pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d")
    rename = {
        "is_zt": "s_is_zt", "is_auction_limit": "s_is_auction_limit",
        "first_minute": "s_first_minute", "first_idx": "s_first_idx",
        "n_break": "s_n_break", "seal_ratio": "s_seal_ratio",
        "seal_secs": "s_seal_secs", "touched": "s_touched",
        "post_seal_amt_ratio": "s_post_seal_amt_ratio",
        "close_dist_to_limit": "s_close_dist_to_limit", "n_bars": "s_n_bars",
    }
    rows = []
    for dt, g in m.groupby("date", sort=True):
        lp = lp_map.get(dt)
        if lp is None:
            continue
        rec = rebuild_seal(g.sort_values("time"), lp)
        rec.pop("last_idx", None)
        rec.pop("n_touch_segs", None)
        rec = {rename.get(k, k): v for k, v in rec.items()}
        rec["code"] = code
        rec["date"] = dt
        rows.append(rec)
    return pd.DataFrame(rows)


SEAL_FEATURES = [
    "s_is_zt", "s_is_auction_limit", "s_first_minute", "s_first_idx", "s_n_break",
    "s_seal_ratio", "s_seal_secs", "s_touched", "s_post_seal_amt_ratio",
    "s_close_dist_to_limit", "s_n_bars",
]
