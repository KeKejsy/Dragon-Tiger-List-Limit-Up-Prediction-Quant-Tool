"""标签生成：从日线构造 T+1 的预测标签。

主标签（模型训练目标）
    y_limit          T+1 收盘涨停
    y_limit_tradable T+1 收盘涨停 且 可成交（开盘没有一字封死）

辅助输出（不参与训练，给交易决策）
    y_5pct           T+1 收盘涨幅 >= 5%
    gap / intraday / ret_t1   T+1 的收益分解

设计要点
1. 涨停价基准用 T+1 日的 preclose（交易所口径），不是 T 日 close。
   除权日两者不同，用 T 日 close 会算错。
2. 停牌导致 T 与 T+1 间隔过大时，标签置为无效（valid=False）。
3. 涨停价为 None（新股无涨跌幅限制期）时，标签无效。
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config.regime import is_main_board
from src.labels.limit_price import TOL, limit_price

REQUIRED_COLS = {"date", "open", "high", "low", "close", "preclose"}


@dataclass
class LabelConfig:
    """阈值配置。"""
    limit_pct: float = 0.05       # 辅助标签：收盘涨幅 >= 5%
    open_profit_pct: float = 0.03  # 辅助标签：开盘买→收盘卖 >= 3%
    max_gap_days: int = 10         # T 与 T+1 间隔超过此天数视为停牌，标签无效


def build_labels(
    daily: pd.DataFrame,
    code: str,
    is_st: bool = False,
    cfg: LabelConfig | None = None,
) -> pd.DataFrame:
    """为单只股票生成逐日标签。

    参数
        daily: 日线，必须含 date/open/high/low/close/preclose，按日期升序
        code:  6 位代码，用于判断板块与涨跌幅比例
        is_st: 是否 ST。ST 状态会变，跨年时建议分段调用
        cfg:   阈值配置

    返回
        每个交易日一行，最后一行的 T+1 不存在，标签为 NaN
    """
    cfg = cfg or LabelConfig()

    missing = REQUIRED_COLS - set(daily.columns)
    if missing:
        raise ValueError(f"日线缺少字段: {missing}")
    if not is_main_board(code):
        raise ValueError(f"{code} 不是沪深主板，本项目只处理主板")

    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    for c in ("open", "high", "low", "close", "preclose"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # T+1 的字段右移一行
    df["next_date"] = df["date"].shift(-1)
    n_open = df["open"].shift(-1)
    n_high = df["high"].shift(-1)
    n_low = df["low"].shift(-1)
    n_close = df["close"].shift(-1)
    n_pre = df["preclose"].shift(-1)

    # T+1 的涨跌幅比例与涨停价（按 T+1 自身的前收盘算，不用 T 日 close）
    ratios = [
        limit_price(p, code, is_st, d.date()) if pd.notna(p) and pd.notna(d) else None
        for p, d in zip(n_pre, df["next_date"])
    ]
    df["lp_next"] = ratios

    # 基础校验
    # 注：东财/新浪日线的 preclose 恒等于未复权昨收，当 T+1 发生送转除权时，
    # |open/preclose - 1| 或 |close/preclose - 1| 会超过 12%（主板正常涨跌停 ±10%，
    # 低价股最小变动单位取整极限 11.11%）。若数据源给了真实除权 preclose（比值在 ±12% 内）
    # 则照常计算；若未除权导致 >12% 跳变，真实涨停价与跳空均不可知，置为无效防 -30% 假暴跌污染训练。
    gap_days = (df["next_date"] - df["date"]).dt.days
    with np.errstate(invalid="ignore", divide="ignore"):
        unadj_exdiv = (
            ((n_open / n_pre - 1).abs() > 0.12)
            | ((n_close / n_pre - 1).abs() > 0.12)
        ).fillna(False)
    valid = (
        df["next_date"].notna()
        & df["lp_next"].notna()
        & (gap_days <= cfg.max_gap_days)
        & n_close.notna()
        & (~unadj_exdiv)
    )

    with np.errstate(invalid="ignore"):
        lp = df["lp_next"]
        df["y_limit"] = np.where(valid, (n_close >= lp - TOL).astype(float), np.nan)

        # 可成交 = T+1 开盘价低于涨停价（集合竞价没封死）
        tradable = valid & (n_open < lp - TOL)
        df["y_limit_tradable"] = np.where(
            tradable, (n_close >= lp - TOL).astype(float), np.nan
        )

        # 辅助标签
        day_ret = n_close / n_pre - 1
        df["y_5pct"] = np.where(valid, (day_ret >= cfg.limit_pct).astype(float), np.nan)

        intraday = n_close / n_open - 1
        df["y_open_profit"] = np.where(
            tradable, (intraday >= cfg.open_profit_pct).astype(float), np.nan
        )

        # 收益分解（全部以 T+1 的前收盘为基准，便于和涨跌幅对照）
        df["gap"] = np.where(valid, (n_open / n_pre - 1) * 100, np.nan)
        df["intraday"] = np.where(valid, intraday * 100, np.nan)
        df["ret_t1"] = np.where(valid, day_ret * 100, np.nan)

    df["valid"] = valid.astype(int)
    df["code"] = code

    return df[
        [
            "code", "date", "next_date", "preclose", "close", "lp_next",
            "y_limit", "y_limit_tradable", "y_5pct", "y_open_profit",
            "gap", "intraday", "ret_t1", "valid",
        ]
    ]


def label_summary(labels: pd.DataFrame) -> dict:
    """标签分布的快速摘要，用于 sanity check。"""
    v = labels[labels["valid"] == 1]
    out = {"样本数": len(v)}
    for col, name in [
        ("y_limit", "收盘涨停"),
        ("y_limit_tradable", "可成交且涨停"),
        ("y_5pct", "收盘涨≥5%"),
        ("y_open_profit", "开盘买赚≥3%"),
    ]:
        s = v[col].dropna()
        out[name] = f"{s.mean()*100:.1f}% ({int(s.sum())})" if len(s) else "n/a"
    for col, name in [("gap", "隔夜跳空均值"), ("intraday", "日内收益均值"), ("ret_t1", "次日收益均值")]:
        s = v[col].dropna()
        out[name] = f"{s.mean():.2f}%" if len(s) else "n/a"
    return out
