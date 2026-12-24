"""全主板真实市场与打板情绪周期特征（r_*）。

为什么不能只靠龙虎榜聚合市场情绪（src/features/lhb.py::_market_features）
    1. 龙虎榜「涨幅偏离 7%」是相对指数偏离：大盘涨 >3% 时，个股 +10% 涨停也不足 7% 偏离，
       f_core_n 骤降甚至清零，模型把牛市暴涨误判为冰点。
    2. A 股短线资金决策的第一锚点是**赚钱效应周期**：全市场真实涨停/跌停家数、全市场炸板率、
       空间板高度（最高连板），以及最核心的「昨日涨停股今日平均竞价溢价与收盘收益」与
       「昨日炸板股今日平均大面程度」。

全部指标直接由本地 3,250 只主板股票日线（data/raw/daily/*.parquet）聚合生成，
零网络请求，且严格只用 T 日 15:00 收盘及以前的数据（昨日涨停股在 T 日的表现于 T 日 15:00 已确定）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config.regime import is_main_board
from src.labels.limit_price import TOL, limit_price

MARKET_REGIME_COLS = [
    "r_mkt_eq_ret",          # 全主板等权日收益
    "r_mkt_amt_ret",         # 全主板成交额加权日收益（大盘主板指数代理）
    "r_zt_count",            # 全主板真实收盘涨停家数
    "r_dt_count",            # 全主板真实收盘跌停家数（核按钮恐慌指标）
    "r_zt_ratio",            # 涨停家数占活跃主板股比例
    "r_broke_rate",          # 全主板真实炸板率 = 触板未封 / (封死涨停 + 触板未封)
    "r_max_streak",          # 全主板空间板高度（当日最高连板数）
    "r_n_streak_2plus",      # 全主板连板梯队厚度（>=2 连板家数）
    "r_prev_zt_open_prem",   # 昨日涨停股 -> 今日竞价平均高开溢价率（接力意愿温度计）
    "r_prev_zt_ret",         # 昨日涨停股 -> 今日收盘平均涨跌幅（接力赚钱效应）
    "r_prev_broken_ret",     # 昨日炸板股 -> 今日收盘平均涨跌幅（大面惩罚烈度）
    "r_prev_zt_ret_ma3",     # 近 3 日接力赚钱效应均值（情绪周期位置）
    "r_prev_zt_ret_chg3",    # 接力赚钱效应较 3 日前变化（升温 vs 退潮拐点）
    # --- 中期市场趋势与量能水位（均严格向后滚动，无未来函数）---
    "r_mkt_ret_5d",          # 全主板成交额加权指数近 5 日累计收益
    "r_mkt_ret_20d",         # 全主板成交额加权指数近 20 日累计收益
    "r_mkt_ma20_dev",        # 主板合成指数相对 20 日均线偏离（牛熊位置）
    "r_mkt_amt_ratio5",      # 今日主板总成交额 / 前 5 日均额（短期放缩量）
    "r_mkt_amt_ratio20",     # 今日主板总成交额 / 前 20 日均额（中期流动性水位）
    "r_dt_count_ma5",        # 近 5 日跌停家数均值（持续阴跌 vs 单日脉冲冰点）
    "r_zt_dt_spread",        # 多空情绪净差 = (涨停-跌停) / (涨停+跌停+1)
]

REGIME_MKT_FEATURES = MARKET_REGIME_COLS + [
    "r_excess_ret_1",        # 个股当日相对主板成交额加权指数的超额收益
]


def _limit_down_price(preclose: np.ndarray, ratio: float = 0.10) -> np.ndarray:
    """主板普通股跌停价近似（Decimal 精确半进位在 3250×1600 级全表上慢 30 倍，这里用 +1e-8 半进位精确等价）。"""
    return np.floor(preclose * (1.0 - ratio) * 100.0 + 0.5 + 1e-8) / 100.0


def _limit_up_vec(preclose: np.ndarray, ratio: float = 0.10) -> np.ndarray:
    """与 Decimal ROUND_HALF_UP 等价的向量化涨停价（主板非 ST 10%）。"""
    return np.floor(preclose * (1.0 + ratio) * 100.0 + 0.5 + 1e-8) / 100.0


def extract_stock_daily_flags(daily: pd.DataFrame, code: str) -> pd.DataFrame:
    """从单只主板日线提取用于全市场情绪聚合的逐日原子字段。"""
    if not is_main_board(code) or daily is None or daily.empty:
        return pd.DataFrame()

    d = daily[["date", "open", "high", "low", "close", "preclose"] +
              (["amount"] if "amount" in daily.columns else [])].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "preclose"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    amt = pd.to_numeric(d["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "amount" in d.columns else np.ones(len(d))

    o = d["open"].to_numpy(dtype=float)
    h = d["high"].to_numpy(dtype=float)
    l = d["low"].to_numpy(dtype=float)
    c = d["close"].to_numpy(dtype=float)
    pre = d["preclose"].to_numpy(dtype=float)

    with np.errstate(invalid="ignore", divide="ignore"):
        ret = c / pre - 1.0
        gap = o / pre - 1.0
        # 剔除未复权除权跳变日（|ret|>12% 或 |gap|>12%），防止污染全市场涨跌均值与跌停统计
        exdiv = (np.abs(ret) > 0.12) | (np.abs(gap) > 0.12) | (~np.isfinite(ret)) | (pre <= 0)

    lp = _limit_up_vec(pre, 0.10)
    ldp = _limit_down_price(pre, 0.10)

    is_zt = (~exdiv) & (c >= lp - TOL)
    is_dt = (~exdiv) & (c <= ldp + TOL)
    is_broke = (~exdiv) & (h >= lp - TOL) & (~is_zt)

    # 连板高度（严格因果）
    zt_int = is_zt.astype(np.int32)
    s_zt = pd.Series(zt_int)
    grp = (s_zt == 0).cumsum()
    streak = s_zt.groupby(grp).cumsum().to_numpy(dtype=np.int32)

    # 昨日状态（严格取本股上一交易日，且间隔 <= 10 天防长期停牌复牌失真）
    gap_days = d["date"].diff().dt.days.fillna(999).to_numpy()
    contig = (gap_days <= 10) & (~exdiv)
    prev_zt = np.concatenate(([False], is_zt[:-1])) & contig
    prev_broke = np.concatenate(([False], is_broke[:-1])) & contig

    out = pd.DataFrame({
        "date": d["date"],
        "valid": (~exdiv).astype(np.int8),
        "ret": np.where(~exdiv, ret, np.nan),
        "gap": np.where(~exdiv, gap, np.nan),
        "amt": np.where(~exdiv, np.maximum(amt, 0.0), 0.0),
        "is_zt": zt_int,
        "is_dt": is_dt.astype(np.int8),
        "is_broke": is_broke.astype(np.int8),
        "streak": streak,
        "prev_zt": prev_zt.astype(np.int8),
        "prev_broke": prev_broke.astype(np.int8),
    })
    return out[out["valid"] == 1].reset_index(drop=True)


def aggregate_market_regime(stock_flags: pd.DataFrame) -> pd.DataFrame:
    """把全部股票的逐日原子标记聚合成每个交易日一行的全市场情绪表。"""
    if stock_flags.empty:
        return pd.DataFrame(columns=["上榜日"] + MARKET_REGIME_COLS)

    f = stock_flags.copy()
    f["w_ret"] = f["ret"] * f["amt"]
    f["pzt_gap"] = np.where(f["prev_zt"] == 1, f["gap"], np.nan)
    f["pzt_ret"] = np.where(f["prev_zt"] == 1, f["ret"], np.nan)
    f["pbrk_ret"] = np.where(f["prev_broke"] == 1, f["ret"], np.nan)
    f["is_s2"] = (f["streak"] >= 2).astype(np.int32)

    g = f.groupby("date", sort=True).agg(
        n_active=("valid", "sum"),
        r_mkt_eq_ret=("ret", "mean"),
        w_ret_sum=("w_ret", "sum"),
        amt_sum=("amt", "sum"),
        r_zt_count=("is_zt", "sum"),
        r_dt_count=("is_dt", "sum"),
        broke_count=("is_broke", "sum"),
        r_max_streak=("streak", "max"),
        r_n_streak_2plus=("is_s2", "sum"),
        r_prev_zt_open_prem=("pzt_gap", "mean"),
        r_prev_zt_ret=("pzt_ret", "mean"),
        r_prev_broken_ret=("pbrk_ret", "mean"),
    ).reset_index()

    g["r_mkt_amt_ret"] = np.where(g["amt_sum"] > 0, g["w_ret_sum"] / g["amt_sum"], g["r_mkt_eq_ret"])
    g["r_zt_ratio"] = g["r_zt_count"] / g["n_active"].clip(lower=1)
    touched_total = (g["r_zt_count"] + g["broke_count"]).clip(lower=1)
    g["r_broke_rate"] = np.where((g["r_zt_count"] + g["broke_count"]) > 0,
                                 g["broke_count"] / touched_total, 0.0)

    # 严格向后看的情绪均线与拐点（含当日收盘已确定的接力收益，无任何未来 shift(-k)）
    g["r_prev_zt_ret_ma3"] = g["r_prev_zt_ret"].rolling(3, min_periods=1).mean()
    g["r_prev_zt_ret_chg3"] = g["r_prev_zt_ret"] - g["r_prev_zt_ret"].shift(3)

    # 中期市场趋势与量能水位（均只依赖 <= T 收盘数据，合成指数从序列首日累乘，截断一致性精确成立）
    mkt_ret_clean = g["r_mkt_amt_ret"].fillna(0.0).clip(-0.15, 0.15)
    mkt_idx = (1.0 + mkt_ret_clean).cumprod()
    g["r_mkt_ret_5d"] = mkt_idx / mkt_idx.shift(5) - 1.0
    g["r_mkt_ret_20d"] = mkt_idx / mkt_idx.shift(20) - 1.0
    ma20 = mkt_idx.rolling(20, min_periods=5).mean()
    g["r_mkt_ma20_dev"] = mkt_idx / ma20.replace(0, np.nan) - 1.0

    amt_ma5 = g["amt_sum"].shift(1).rolling(5, min_periods=2).mean()
    amt_ma20 = g["amt_sum"].shift(1).rolling(20, min_periods=5).mean()
    g["r_mkt_amt_ratio5"] = g["amt_sum"] / amt_ma5.replace(0, np.nan)
    g["r_mkt_amt_ratio20"] = g["amt_sum"] / amt_ma20.replace(0, np.nan)
    g["r_dt_count_ma5"] = g["r_dt_count"].rolling(5, min_periods=1).mean()
    g["r_zt_dt_spread"] = (g["r_zt_count"] - g["r_dt_count"]) / (g["r_zt_count"] + g["r_dt_count"] + 1.0)

    g = g.rename(columns={"date": "上榜日"})
    return g[["上榜日"] + MARKET_REGIME_COLS].sort_values("上榜日").reset_index(drop=True)


def attach_regime_features(df: pd.DataFrame, regime_df: pd.DataFrame) -> pd.DataFrame:
    """将全市场情绪表并入样本表，并生成个股超额收益特征。"""
    r = regime_df.copy()
    r["上榜日"] = pd.to_datetime(r["上榜日"])
    out = df.copy()
    out["上榜日"] = pd.to_datetime(out["上榜日"])
    drop_existing = [c for c in REGIME_MKT_FEATURES if c in out.columns]
    if drop_existing:
        out = out.drop(columns=drop_existing)
    out = out.merge(r, on="上榜日", how="left")
    out["r_excess_ret_1"] = out["f_pct_chg"] - out["r_mkt_amt_ret"]
    return out
