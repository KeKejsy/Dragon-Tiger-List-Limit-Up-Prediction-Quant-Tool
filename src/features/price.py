"""量价特征：只依赖日线，窗口全部以 T 日为右端点。

预测时点是 T 日盘后，T 日收盘价/成交量已经确定，所以 rolling().mean() 这类
「含当日」的窗口是合法的。真正禁止的是把 T+1 及以后的数据拉进来，
因此本文件里所有滚动窗口都不允许 shift(-k)。

唯一用 shift(1) 的是「量比」——不是防泄漏，而是行业口径：
量比 = 当日成交量 / 前 5 日平均成交量，基准本身就不含当日。
"""
import numpy as np
import pandas as pd

from src.config.regime import is_main_board
from src.labels.limit_price import TOL, limit_price

REQUIRED = {"date", "open", "high", "low", "close", "preclose", "volume"}

# 板型编码，用整数方便直接进模型
BOARD_NONE, BOARD_TURNOVER, BOARD_T, BOARD_YIZI = 0, 1, 2, 3


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_price_features(
    daily: pd.DataFrame,
    code: str,
    is_st: bool = False,
    vol_window: int = 5,
    data_start: str = "2020-01-02",
) -> pd.DataFrame:
    """为单只股票生成逐日量价特征。

    参数
        daily: 日线，含 date/open/high/low/close/preclose/volume，按日期升序
               可选 amount / turn
        code:  6 位代码
        is_st: 是否 ST（影响涨停价比例）
        data_start: 本批日线的起始日。序列起点贴着它说明该股上市早于数据范围，
               此时「上市天数」不可知，统一记为 9999 并关掉次新标记，
               否则 2020 年初所有老股都会被误判成次新股。
               局限：2019 年底上市的新股会被当成老股，影响约 5 个月。
    返回
        每个交易日一行，特征列前缀 p_
    """
    if not is_main_board(code):
        raise ValueError(f"{code} 不是沪深主板")
    missing = REQUIRED - set(daily.columns)
    if missing:
        raise ValueError(f"日线缺少字段: {missing}")

    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    for c in ("open", "high", "low", "close", "preclose", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    o, h, l, c, pre = df["open"], df["high"], df["low"], df["close"], df["preclose"]

    # ---- 前复权序列（施工单 F-1）----
    # 不复权的价格序列在除权日会跳空，p_ret_k / p_ma*_dev / p_rsi14 / p_new_high_20
    # 全部会读到一个假跌幅：600766 在 2024-06-05 显示 −96.4%（缩股），
    # 全库有 1,761 条 |涨跌幅| > 11% 的记录，主板不可能跌这么多，全是除权。
    #
    # **不能用 preclose/昨收 反推**：实测 800 只票，这个比值恒等于 1，
    # 说明数据源给的 preclose 就是昨收（未做除权调整），推不出因子。
    #
    # 只能用「涨跌幅异常」识别未复权的除权日：
    #     主板涨跌停 ±10%、ST ±5%，|pct| > 12% 只能是未调整 preclose 的除权跳变。
    #     复权序列锚定序列首日（严格因果 cumprod，不除以序列末日 _adj.iloc[-1]，
    #     确保未来新增除权日绝不引起历史行浮点漂移）；
    #     除权当天 preclose 仍是除权前口径，用除权后开盘价 o 作为当日有效基准 pre_eff，
    #     避免 p_gap_open / p_amplitude / p_dist_to_limit 在除权日产生 -50% 假崩盘。
    _pct = (c / pre - 1).replace([np.inf, -np.inf], np.nan)
    _opct = (o / pre - 1).replace([np.inf, -np.inf], np.nan)
    _ex = ((_pct.abs() > 0.12) | (_opct.abs() > 0.12)).fillna(False)
    _ratio = np.where(_ex, 1.0 / (1.0 + _pct.fillna(0.0)), 1.0)
    _adj = pd.Series(_ratio, index=df.index).cumprod()
    ac = c * _adj
    ao, ah, al = o * _adj, h * _adj, l * _adj
    pre_eff = pd.Series(np.where(_ex, o, pre), index=df.index)
    df["p_adj_factor"] = _adj.round(6)
    df["p_is_exdiv"] = _ex.astype(int)

    # 涨停价逐行算（未复权除权日退回 pre_eff，防止算成除权前 2 倍价格）
    lp = np.array([
        limit_price(p, code, is_st, d.date()) if pd.notna(p) and pd.notna(d) else np.nan
        for p, d in zip(pre_eff, df["date"])
    ], dtype=float)
    df["p_limit_price"] = lp

    at_limit = c >= lp - TOL
    open_limit = o >= lp - TOL
    low_limit = l >= lp - TOL

    # 板型：一字 / T 字 / 换手板 / 未涨停
    df["p_board_type"] = np.select(
        [at_limit & open_limit & low_limit,
         at_limit & open_limit,
         at_limit],
        [BOARD_YIZI, BOARD_T, BOARD_TURNOVER],
        default=BOARD_NONE,
    )
    df["p_is_zt"] = at_limit.astype(int)
    df["p_dist_to_limit"] = c / lp - 1        # 距涨停还差多少（负值）
    df["p_broke_limit"] = ((h >= lp - TOL) & ~at_limit).astype(int)  # 触板未封，炸板代理

    # 连板数：连续收盘涨停的天数
    zt = at_limit.astype(int)
    grp = (zt == 0).cumsum()
    df["p_zt_streak"] = zt.groupby(grp).cumsum()

    # 收益动量（用前复权，除权日不产生假跌幅）
    for k in (1, 3, 5, 10, 20):
        df[f"p_ret_{k}"] = ac / ac.shift(k) - 1

    # 均线偏离与排列
    ma5, ma10, ma20 = ac.rolling(5).mean(), ac.rolling(10).mean(), ac.rolling(20).mean()
    df["p_ma5_dev"] = ac / ma5 - 1
    df["p_ma10_dev"] = ac / ma10 - 1
    df["p_ma20_dev"] = ac / ma20 - 1
    df["p_ma_align"] = ((ma5 > ma10) & (ma10 > ma20)).astype(int)

    # 波动
    df["p_rsi14"] = _rsi(ac, 14)
    tr = pd.concat([(ah - al), (ah - ac.shift(1)).abs(), (al - ac.shift(1)).abs()],
                   axis=1).max(axis=1)
    df["p_atr14_pct"] = tr.rolling(14).mean() / ac
    df["p_amplitude"] = (h - l) / pre_eff
    df["p_gap_open"] = o / pre_eff - 1

    # 量能（量比口径用前 k 日均量，不含当日）
    min_p = max(2, vol_window - 2)
    vol_base = df["volume"].shift(1).rolling(vol_window, min_periods=min_p).mean()
    df["p_vol_ratio"] = df["volume"] / vol_base.replace(0, np.nan)
    if "amount" in df:
        amt = pd.to_numeric(df["amount"], errors="coerce")
        df["p_amount_yi"] = amt / 1e8
        amt_base = amt.shift(1).rolling(vol_window, min_periods=min_p).mean()
        df["p_amount_ratio"] = amt / amt_base.replace(0, np.nan)
    if "turn" in df:
        df["p_turnover"] = pd.to_numeric(df["turn"], errors="coerce") / 100.0

    # 阶段新高：相对前 20 日最高（min_periods 放宽，避免上市初期全是 NaN）
    df["p_new_high_20"] = ac / ac.rolling(20, min_periods=5).max().shift(1) - 1

    # 上市天数与次新分级。序列起点贴着 data_start → 上市早于数据范围，天数不可知
    listed_before_data = df["date"].iloc[0] <= pd.Timestamp(data_start) + pd.Timedelta(days=7)
    if listed_before_data:
        df["p_listed_days"] = 9999.0
        df["p_is_new_listed"] = 0
        df["p_is_subnew"] = 0
    else:
        df["p_listed_days"] = np.arange(len(df), dtype=float)
        df["p_is_new_listed"] = (df["p_listed_days"] <= 20).astype(int)   # 无涨跌幅限制期附近
        df["p_is_subnew"] = ((df["p_listed_days"] > 20) &
                             (df["p_listed_days"] <= 120)).astype(int)

    return df


PRICE_FEATURES = [
    "p_board_type", "p_is_zt", "p_zt_streak", "p_dist_to_limit", "p_broke_limit",
    "p_ret_1", "p_ret_3", "p_ret_5", "p_ret_10", "p_ret_20",
    "p_ma5_dev", "p_ma10_dev", "p_ma20_dev", "p_ma_align",
    "p_rsi14", "p_atr14_pct", "p_amplitude", "p_gap_open",
    "p_vol_ratio", "p_new_high_20",
    "p_listed_days", "p_is_new_listed", "p_is_subnew",
]
# amount / turn 不是每份日线都有，单独列出来，缺失时从特征清单里剔除
OPTIONAL_PRICE_FEATURES = ["p_amount_yi", "p_amount_ratio", "p_turnover"]
