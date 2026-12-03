"""龙虎榜特征：只依赖 T 日及更早数据的 A 级特征。

分四组
    row     —— 单行即可算出的资金强度、规模、属性
    section —— 当日截面（同一天上榜股票之间比较），只用当日数据
    market  —— 当日市场情绪（从龙虎榜聚合得到；日线到位后再补涨停/炸板口径）
    history —— 个股历史股性，严格只用 T 之前的样本

防未来函数的三条硬规则
1. 任何 shift 只允许 shift(+k)，禁止 shift(-k)。
2. history 组的分子分母全部取「当前行之前」的累计量（用 cumsum 的错位实现）。
3. market 组的滚动统计必须先 shift(1)，把当日排除在基准之外。

这三条由 tests/test_features_lhb.py::TestNoLookahead 用截断法强制校验。
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# 池子划分：涨幅偏离 7%（单日榜）与三日累计涨幅偏离（三日榜）分开标记
POOL_SINGLE = "single"
POOL_THREE_DAY = "three_day"
POOL_OTHER = "other"

CN_DATE = "上榜日"
CN_CODE = "代码"
CN_NET = "龙虎榜净买额"
CN_BUY = "龙虎榜买入额"
CN_SELL = "龙虎榜卖出额"
CN_AMT = "龙虎榜成交额"
CN_MKT_AMT = "市场总成交额"
CN_CAP = "流通市值"
CN_TURN = "换手率"
CN_CLOSE = "收盘价"
CN_PCT = "涨跌幅"
CN_REASON = "上榜原因"
CN_AFTER1 = "上榜后1日"
CN_NET_RATIO = "净买额占总成交比"
CN_AMT_RATIO = "成交额占总成交比"

REQUIRED = [CN_DATE, CN_CODE, CN_NET, CN_BUY, CN_SELL, CN_AMT, CN_MKT_AMT,
            CN_CAP, CN_TURN, CN_CLOSE, CN_PCT, CN_REASON, CN_NET_RATIO, CN_AMT_RATIO]


@dataclass
class LhbFeatureConfig:
    hist_windows: tuple[int, ...] = (60, 250)  # 历史上榜次数的回看窗口（自然日）
    mkt_baseline: int = 20                     # 市场情绪基准的均值窗口
    buy_sell_cap: float = 20.0                 # 买卖比的截断上限，防极值
    min_hist_samples: int = 3                  # 历史胜率至少要几个样本才输出


def classify_pool(reason: str) -> str:
    """把上榜原因文本归到池子。

    三日榜的判定用「连续三个交易日」，比用 reason_type 更可靠，
    因为原表的 reason_type 把 12% 的 ST 三日榜漏进了「其他」。
    """
    r = str(reason)
    is_3d = ("连续三个交易日" in r) or ("连续3个交易日" in r) or ("3个交易日" in r)
    # 注意：「有价格涨跌幅限制的...」里含「跌幅」二字，不能直接用来判方向，
    # 否则深市这批单日涨幅榜（约 7,500 行）会被整批误判成下跌榜。
    down = ("跌幅偏离" in r) or ("价格跌幅" in r) or ("负向" in r)
    up = ("涨幅" in r) and not down
    if not up:
        return POOL_OTHER
    if is_3d:
        return POOL_THREE_DAY
    # 单日榜：文本里带 7%（含 "10.07%" 这类实际值写法）
    if "7%" in r:
        return POOL_SINGLE
    return POOL_OTHER


def _collapse_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """同一只股票同一天可能因多个标准同时上榜（涨幅偏离 + 换手率 + 振幅）。

    合并原因、取各标记的并集仍然是对的：直接丢行会凭空损失 14.6% 的样本
    （72,373 个 (代码, 日期) 里 10,559 组是多行，共 22,441 行）。

    **资金字段组内不一致，2026-12-02 实测：**
        10,559 个重复组里，6,038 组（57%）的 `龙虎榜净买额` 并不相同，
        买入额 / 卖出额同理；只有收盘价、换手率组内一致。
        所以必须丢一部分，问题是留哪一条。

    **2026-12-03（P2-21）改成确定性选择**：
        旧写法 `drop_duplicates([代码, 日期])` 留组内行序第一条，而东财接口
        返回顺序不稳定 —— 同一份数据换个顺序重跑，`f_mkt_net_sum` 就整列漂移
        （P0-3 踩过，1,339 个交易日）。

        现在先按池子优先级排序（single > three_day > other），再取第一条：
        单日涨幅榜的资金最干净，三日榜次之，换手/振幅/跌幅榜最后。选择与输入
        行序无关，同一份数据怎么打乱都得到同一个结果。

        去重后按原始行序排回来，保证输出的行顺序与以前一致（首次出现顺序），
        下游 merge 不受影响。

    仍然不完美：组内资金取哪条本身没有"正确答案"，交易所只报一条合并值。
    但至少现在它是可复现的，不再是"看接口心情"。
    """
    _ORDER = {POOL_SINGLE: 0, POOL_THREE_DAY: 1, POOL_OTHER: 2}
    d = df.copy()
    d["_p"] = d[CN_REASON].map(classify_pool)
    d["_is_single"] = (d["_p"] == POOL_SINGLE).astype(int)
    d["_is_3day"] = (d["_p"] == POOL_THREE_DAY).astype(int)
    d["_ord"] = d["_p"].map(_ORDER).fillna(9)
    d["_seq"] = np.arange(len(d))

    flags = (
        d.groupby([CN_CODE, CN_DATE], as_index=False)
        .agg(
            f_is_single=("_is_single", "max"),
            f_is_3day=("_is_3day", "max"),
            f_n_reason=("_is_single", "size"),
            reason_all=(CN_REASON, lambda s: " | ".join(sorted(set(map(str, s))))),
        )
    )
    base = (d.sort_values([CN_CODE, CN_DATE, "_ord", "_seq"], kind="stable")
             .drop_duplicates([CN_CODE, CN_DATE])
             .sort_values("_seq", kind="stable")
             .drop(columns=["_p", "_is_single", "_is_3day", "_ord", "_seq"]))
    out = base.merge(flags, on=[CN_CODE, CN_DATE], how="left")

    # 池子优先级：单日榜 > 三日榜 > 其他（同时命中时按单日榜算，它是更干净的资金信号）
    out["pool"] = np.select(
        [out["f_is_single"] == 1, out["f_is_3day"] == 1],
        [POOL_SINGLE, POOL_THREE_DAY],
        default=POOL_OTHER,
    )
    return out


def _row_features(df: pd.DataFrame, cfg: LhbFeatureConfig) -> pd.DataFrame:
    net = df[CN_NET].astype(float)
    buy = df[CN_BUY].astype(float)
    sell = df[CN_SELL].astype(float)
    amt = df[CN_AMT].astype(float)
    cap = df[CN_CAP].astype(float).replace(0, np.nan)

    # 资金强度：三个不同分母，让树自己挑
    df["f_net_buy_yi"] = net / 1e8
    df["f_net_buy_ratio"] = df[CN_NET_RATIO] / 100.0      # 净买额 / 该股当日成交额
    df["f_lhb_share"] = df[CN_AMT_RATIO] / 100.0          # 龙虎榜成交额 / 该股当日成交额
    df["f_net_buy_to_cap"] = net / cap * 100.0                  # 净买额 / 流通市值
    df["f_lhb_amt_to_cap"] = amt / cap * 100.0                  # 席位成交 / 流通市值

    # 买卖力量对比
    ratio = buy / sell.replace(0, np.nan)
    df["f_buy_sell_ratio"] = ratio.clip(upper=cfg.buy_sell_cap)
    df["f_buy_concentration"] = buy / amt.replace(0, np.nan)      # 买方占席位总成交的比例

    # 规模与属性
    df["f_turnover"] = df[CN_TURN].astype(float) / 100.0
    df["f_log_cap"] = np.log(cap)
    df["f_log_price"] = np.log(df[CN_CLOSE].astype(float).replace(0, np.nan))
    df["f_pct_chg"] = df[CN_PCT].astype(float) / 100.0

    df["f_is_st"] = df["is_st"].astype(int) if "is_st" in df else 0
    df["f_is_sh"] = df[CN_CODE].astype(str).str.startswith("6").astype(int)
    return df


def _section_features(df: pd.DataFrame) -> pd.DataFrame:
    """当日截面。同一天内的排名只用到当日数据，T 日盘后全部可见。

    ⚠️ 这里有个必须守住的细节：截面特征**不能留下 NaN**。
    原本的写法是 `net.where(core).groupby(...).rank()`，非核心池样本全部变成 NaN。
    LightGBM 会把 NaN 当成一个可分裂的取值学进去 —— 2026-11-28 实测，训练集
    51.8% 是 NaN（对应 other 池，涨停率 8.8%），但模型对单个 NaN 样本给出
    +0.68 的 SHAP 正贡献。平时核心池占一半没暴露；一旦某天核心池骤降到 4/29
    （2026-11-27 指数涨 3.73%，个股涨停 10% 的偏离值只有 6.27%，不足 7% 门槛，
    单日涨幅榜清零），整表 86% 是 NaN，模型会给所有票都打高分。

    所以：排名仍只在核心池内做（跌幅榜的高净买额不该挤掉涨幅榜），
    但非核心池的排名填成「排在核心池之后」这个确定性值，不留空洞。
    """
    core = df["pool"].isin([POOL_SINGLE, POOL_THREE_DAY])
    df["f_peer_n"] = df.groupby(CN_DATE)["代码"].transform("size")
    # f_core_n 是「当日核心池只数」，同一交易日的所有票都该拿到同一个数。
    # 不能用 df[core].groupby(...).transform("size") —— 那是先过滤成子表再算，
    # 非核心池的票拿到 NaN，填 0 后语义就变成「这只票不在核心池」，与 f_is_core 重复，
    # 而且模型会把这个 0 学成强信号（实测 SHAP +0.97，直接把未封板的票推到 93%）。
    core_cnt = df[core].groupby(CN_DATE)["代码"].size()
    df["f_core_n"] = df[CN_DATE].map(core_cnt).fillna(0).astype(int)
    df["f_is_core"] = core.astype(int)          # 显式告诉模型「是不是核心池」

    net = df[CN_NET].astype(float)
    rank = net.where(core).groupby(df[CN_DATE]).rank(ascending=False, method="min")
    # 非核心池 = 排在核心池全体之后
    df["f_rank_net_buy"] = rank.fillna(df["f_core_n"] + 1)
    # 分母用「当日上榜总数」，这样 (0,1] 区间天然可解释
    df["f_rank_net_buy_pct"] = df["f_rank_net_buy"] / df["f_peer_n"].clip(lower=1)

    g = net.where(core).groupby(df[CN_DATE])
    mean = g.transform("mean")
    std = g.transform("std").replace(0, np.nan)
    # 当天没有核心池时，基准退回全池，避免整列 NaN
    mean = mean.fillna(net.groupby(df[CN_DATE]).transform("mean"))
    std = std.fillna(net.groupby(df[CN_DATE]).transform("std").replace(0, np.nan))
    df["f_net_buy_z"] = (net - mean) / std

    # 当日资金集中度：本股净买额 / 当日正净买额合计（分母用全池，本来就是「当日合计」）
    pos_sum = net.where(net > 0).groupby(df[CN_DATE]).transform("sum")
    df["f_net_buy_share"] = net / pos_sum.replace(0, np.nan)
    return df


def _market_features(df: pd.DataFrame, cfg: LhbFeatureConfig) -> pd.DataFrame:
    """当日市场情绪。基准用「前 k 日」的均值，必须 shift(1)。"""
    core = df["pool"].isin([POOL_SINGLE, POOL_THREE_DAY])
    d = pd.DataFrame({
        "date": df[CN_DATE],
        "n_all": 1,
        "n_core": core.astype(int),
        "net_sum": df[CN_NET].astype(float),
        "net_pos": (df[CN_NET].astype(float) > 0).astype(int),
    }).groupby("date").agg(
        n_all=("n_all", "sum"), n_core=("n_core", "sum"),
        net_sum=("net_sum", "sum"), net_pos=("net_pos", "sum"),
    ).sort_index()

    d["f_mkt_n_lhb"] = d["n_all"]
    d["f_mkt_n_core"] = d["n_core"]
    d["f_mkt_net_sum_yi"] = d["net_sum"] / 1e8
    d["f_mkt_net_pos_ratio"] = d["net_pos"] / d["n_all"]

    # 情绪温度：当日强势股数量 / 前 20 日均值
    base = d["n_core"].shift(1).rolling(cfg.mkt_baseline, min_periods=5).mean()
    d["f_mkt_heat"] = d["n_core"] / base.replace(0, np.nan)
    d["f_mkt_n_core_chg"] = d["n_core"] - d["n_core"].shift(1)
    d["f_mkt_net_sum_chg"] = d["f_mkt_net_sum_yi"] - d["f_mkt_net_sum_yi"].shift(1)

    keep = ["f_mkt_n_lhb", "f_mkt_n_core", "f_mkt_net_sum_yi", "f_mkt_net_pos_ratio",
            "f_mkt_heat", "f_mkt_n_core_chg", "f_mkt_net_sum_chg"]
    return df.merge(d[keep].rename_axis(CN_DATE).reset_index(), on=CN_DATE, how="left")


def _history_features(df: pd.DataFrame, cfg: LhbFeatureConfig) -> pd.DataFrame:
    """个股历史股性。全部统计量只用当前行之前的样本。"""
    out_cols = ([f"f_hist_n_{w}" for w in cfg.hist_windows]
                + ["f_hist_n_total", "f_days_since_last",
                   "f_hist_after1_mean", "f_hist_win_rate", "f_hist_limit_rate",
                   "f_days_listed"])
    for c in out_cols:
        df[c] = np.nan

    df = df.sort_values([CN_CODE, CN_DATE]).reset_index(drop=True)
    after1 = pd.to_numeric(df[CN_AFTER1], errors="coerce").to_numpy()

    for _, idx in df.groupby(CN_CODE, sort=False).indices.items():
        idx = np.sort(idx)
        dates = df.loc[idx, CN_DATE].to_numpy().astype("datetime64[D]")
        y = after1[idx]
        n = len(idx)

        # 前 i 行（不含当前行）的累计量：先算 cumsum 再整体错位一格
        ok = ~np.isnan(y)
        cs = np.cumsum(np.where(ok, y, 0.0))
        cnt = np.cumsum(ok.astype(float))
        cwin = np.cumsum(np.where(ok & (y > 0), 1.0, 0.0))
        clim = np.cumsum(np.where(ok & (y >= 9.5), 1.0, 0.0))

        prev_cnt = np.concatenate(([0.0], cnt[:-1]))
        prev_sum = np.concatenate(([0.0], cs[:-1]))
        prev_win = np.concatenate(([0.0], cwin[:-1]))
        prev_lim = np.concatenate(([0.0], clim[:-1]))

        with np.errstate(invalid="ignore", divide="ignore"):
            df.loc[idx, "f_hist_n_total"] = np.arange(n)
            df.loc[idx, "f_hist_after1_mean"] = np.where(
                prev_cnt >= cfg.min_hist_samples, prev_sum / prev_cnt, np.nan)
            df.loc[idx, "f_hist_win_rate"] = np.where(
                prev_cnt >= cfg.min_hist_samples, prev_win / prev_cnt, np.nan)
            df.loc[idx, "f_hist_limit_rate"] = np.where(
                prev_cnt >= cfg.min_hist_samples, prev_lim / prev_cnt, np.nan)

        # 回看窗口内的上榜次数（不含当日）
        for w in cfg.hist_windows:
            left = np.searchsorted(dates, dates - np.timedelta64(w, "D"), side="left")
            df.loc[idx, f"f_hist_n_{w}"] = np.arange(n) - left

        gap = np.diff(dates).astype(float)
        df.loc[idx, "f_days_since_last"] = np.concatenate(([np.nan], gap))
        df.loc[idx, "f_days_listed"] = (dates - dates[0]).astype(float)

    return df


def build_lhb_features(df: pd.DataFrame, cfg: LhbFeatureConfig | None = None) -> pd.DataFrame:
    """输入主板龙虎榜明细，输出带特征的表。按 code+date 唯一。

    参数
        df: 至少含 REQUIRED 里的列，可含 is_st
    返回
        原列 + f_* 特征列，按 (date, code) 升序
    """
    cfg = cfg or LhbFeatureConfig()
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"龙虎榜缺少字段: {missing}")

    out = df.copy()
    out[CN_DATE] = pd.to_datetime(out[CN_DATE])
    out[CN_CODE] = out[CN_CODE].astype(str).str.zfill(6)
    out = _collapse_duplicates(out).reset_index(drop=True)

    out = _row_features(out, cfg)
    out = _section_features(out)
    out = _market_features(out, cfg)
    out = _history_features(out, cfg)

    return out.sort_values([CN_DATE, CN_CODE]).reset_index(drop=True)


# ---- 特征清单：模型层只从这里取，不要在别处硬编码列名 ----
ROW_FEATURES = [
    "f_net_buy_yi", "f_net_buy_ratio", "f_lhb_share", "f_net_buy_to_cap",
    "f_lhb_amt_to_cap", "f_buy_sell_ratio", "f_buy_concentration",
    "f_turnover", "f_log_cap", "f_log_price", "f_pct_chg",
    "f_is_3day", "f_is_single", "f_is_st", "f_is_sh", "f_n_reason",
]
SECTION_FEATURES = [
    "f_peer_n", "f_core_n", "f_is_core", "f_rank_net_buy", "f_rank_net_buy_pct",
    "f_net_buy_z", "f_net_buy_share",
]
MARKET_FEATURES = [
    "f_mkt_n_lhb", "f_mkt_n_core", "f_mkt_net_sum_yi", "f_mkt_net_pos_ratio",
    "f_mkt_heat", "f_mkt_n_core_chg", "f_mkt_net_sum_chg",
]
HISTORY_FEATURES = [
    "f_hist_n_60", "f_hist_n_250", "f_hist_n_total", "f_days_since_last",
    "f_hist_after1_mean", "f_hist_win_rate", "f_hist_limit_rate", "f_days_listed",
]
LHB_FEATURES = ROW_FEATURES + SECTION_FEATURES + MARKET_FEATURES + HISTORY_FEATURES
