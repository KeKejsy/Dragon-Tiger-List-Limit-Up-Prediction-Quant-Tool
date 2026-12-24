"""龙虎榜营业部席位结构与严格因果历史画像特征（st_*）。

四大核心信号维度
    1. 身份排雷与加持（T 日静态结构，无时序风险）：
       - 东财拉萨散户大本营占比（st_lhasa_buy_ratio / st_lhasa_net_ratio / st_lhasa_buy_cnt）
       - 机构专用与沪深股通占比（st_inst_buy_ratio / st_inst_sell_ratio / st_inst_net_yi / st_inst_net_cnt / st_north_net_ratio）
    2. 盘口博弈与资金集中度（T 日静态结构）：
       - 买一一家独大度（st_buy1_share / st_sell1_share / st_buy1_vs_buy2）
       - 做 T / 买卖对倒度（st_t_trade_ratio / st_overlap_cnt）
    3. 营业部全历史因果画像（st_buyer_hist_*，保留基线口径）
    4. 60 日指数衰减动态席位画像 + 量化/一日游砸盘识别 + 多强席位合力（st_*_ewm_* / st_buyer_hist_t_rate / st_buyer_dump_ratio / st_strong_synergy）：
       - A 股游资与量化席位风格半年一换，无衰减全历史均值会被几年前的旧风格稀释；
       - 采用严格按自然日计算的 60 日半衰期指数衰减（decay = 0.5 ** (Δdays / 60)），
         所有状态仅在结果已于 <= T 收盘揭晓后才入账，截断一致性数学上精确成立；
       - 行为级自动识别量化/高频做 T 马甲席位（近 60 日衰减的历史自身双向做 T 频次），
         以及一日游核按钮砸盘席位占比（近 60 日衰减次日日内均跌 < -1.0% 的买方资金占比）。
"""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np
import pandas as pd

from src.features.lhb import POOL_OTHER, POOL_SINGLE, POOL_THREE_DAY, classify_pool

SEAT_STATIC_FEATURES = [
    "st_lhasa_buy_ratio",      # 拉萨系散户买额 / 买五总买额
    "st_lhasa_net_ratio",      # (拉萨买 - 拉萨卖) / 席位总成交额
    "st_lhasa_buy_cnt",        # 买五中拉萨席位个数 (0~5)
    "st_inst_buy_ratio",       # 机构专用买额 / 买五总买额
    "st_inst_sell_ratio",      # 机构专用卖额 / 卖五总卖额
    "st_inst_net_yi",          # 机构净买入额（亿元）
    "st_inst_net_cnt",         # 机构买席个数 - 机构卖席个数
    "st_north_net_ratio",      # 沪/深股通净额 / 席位总成交额
    "st_buy1_share",           # 买一买额 / 买五总买额（一家独大度）
    "st_sell1_share",          # 卖一卖额 / 卖五总卖额
    "st_buy1_vs_buy2",         # 买一 / 买二 倍数（截断至 10）
    "st_t_trade_ratio",        # 非拉萨席位双向做 T 比例 = sum(min(B,S)) / sum(B+S)
    "st_overlap_cnt",          # 同一具体营业部同时出现在买榜与卖榜的个数
]

SEAT_HIST_FEATURES = [
    "st_buyer_hist_gap",       # 买方席位全历史次日开盘溢价均值（买额加权，贝叶斯平滑）
    "st_buyer_hist_intra",     # 买方席位全历史次日日内涨跌均值（区分锁仓 vs 一日游砸盘）
    "st_buyer_hist_o1o2",      # 买方席位全历史 T+1开->T+2开 收益均值
    "st_buyer_active_n",       # 买方主力席位历史累计上榜活跃度（对数）
]

SEAT_DECAY_FEATURES = [
    "st_buyer_ewm_gap",        # 买方席位近 60 日指数衰减次日开盘溢价（当前风格）
    "st_buyer_ewm_intra",      # 买方席位近 60 日指数衰减次日日内涨跌（锁仓 vs 砸盘）
    "st_buyer_ewm_o1o2",       # 买方席位近 60 日指数衰减隔夜净期望
    "st_seller_ewm_intra",     # 卖方席位近 60 日指数衰减次日日内涨跌（出货席位含金量）
    "st_buyer_hist_t_rate",    # 买方非拉萨席位近 60 日历史双向做 T 频次（因果量化马甲代理）
    "st_buyer_dump_ratio",     # 买方资金中「近60日习惯日内砸盘 (ewm_intra < -1%)」的占比
    "st_strong_synergy",       # 多强席位均衡合力度 = (60日正期望买席占比) * (1 - 买一独大度)
]

SEAT_FEATURES = SEAT_STATIC_FEATURES + SEAT_HIST_FEATURES + SEAT_DECAY_FEATURES


def _is_lhasa(name: pd.Series) -> pd.Series:
    s = name.astype(str)
    return s.str.contains("东方财富", na=False) & s.str.contains("拉萨", na=False)


def _is_inst(name: pd.Series) -> pd.Series:
    return name.astype(str).str.contains("机构专用", na=False)


def _is_north(name: pd.Series) -> pd.Series:
    s = name.astype(str)
    return s.str.contains("股通专用", na=False)


def _dedup_reason_per_stock_day(seats: pd.DataFrame) -> pd.DataFrame:
    """同股同日若同时登单日榜与三日榜，与 src/features/lhb.py 保持完全一致的优先级：
    single > three_day > other，同优先级取总买额最大的一张榜单，杜绝双倍重复累加。
    """
    order_map = {POOL_SINGLE: 0, POOL_THREE_DAY: 1, POOL_OTHER: 2}
    d = seats.copy()
    d["上榜日"] = pd.to_datetime(d["上榜日"])
    d["代码"] = d["代码"].astype(str).str.zfill(6)

    reason_rank = (
        d[["代码", "上榜日", "上榜原因", "买入额"]]
        .groupby(["代码", "上榜日", "上榜原因"], as_index=False)["买入额"].sum()
    )
    reason_rank["_ord"] = reason_rank["上榜原因"].map(classify_pool).map(order_map).fillna(9)
    best_reason = (
        reason_rank.sort_values(["代码", "上榜日", "_ord", "买入额", "上榜原因"],
                                ascending=[True, True, True, False, True], kind="mergesort")
        .drop_duplicates(["代码", "上榜日"])[["代码", "上榜日", "上榜原因"]]
    )
    return d.merge(best_reason, on=["代码", "上榜日", "上榜原因"], how="inner")


class _DecayedStats:
    """严格因果的自然日指数衰减累积器（按需衰减，O(1) 更新与查询）。"""

    def __init__(self, half_life_days: float = 60.0):
        self.lam = math.log(2.0) / float(half_life_days)
        self.w: dict[str, float] = {}
        self.s: dict[str, float] = {}
        self.last_day: dict[str, int] = {}
        self.gw = 0.0
        self.gs = 0.0
        self.g_last: int | None = None

    def _decay(self, prev_d: int, cur_d: int) -> float:
        dt = cur_d - prev_d
        if dt <= 0:
            return 1.0
        return math.exp(-self.lam * dt)

    def add(self, key: str, day_int: int, val: float) -> None:
        if key in self.last_day:
            fac = self._decay(self.last_day[key], day_int)
            self.w[key] = self.w[key] * fac + 1.0
            self.s[key] = self.s[key] * fac + val
        else:
            self.w[key] = 1.0
            self.s[key] = val
        self.last_day[key] = day_int

        if self.g_last is not None:
            gfac = self._decay(self.g_last, day_int)
            self.gw = self.gw * gfac + 1.0
            self.gs = self.gs * gfac + val
        else:
            self.gw = 1.0
            self.gs = val
        self.g_last = day_int

    def global_prior(self, day_int: int, default: float, min_w: float = 15.0) -> tuple[float, bool]:
        if self.g_last is None or self.gw <= 0:
            return default, False
        fac = self._decay(self.g_last, day_int)
        eff_w = self.gw * fac
        if eff_w < min_w:
            return default, False
        return (self.gs * fac) / eff_w, True

    def query(self, key: str, day_int: int, prior: float, prior_weight: float) -> tuple[float, float]:
        """返回 (贝叶斯平滑后的衰减均值, 当前有效衰减样本权重)。"""
        if key not in self.last_day:
            return prior, 0.0
        fac = self._decay(self.last_day[key], day_int)
        ew = self.w[key] * fac
        es = self.s[key] * fac
        return (es + prior_weight * prior) / (ew + prior_weight), ew


def _ts_to_day_int(ts) -> int:
    return int(np.datetime64(ts, "D").astype(np.int64))


def build_seat_features(
    seats: pd.DataFrame,
    outcomes: pd.DataFrame | None = None,
    prior_weight: float = 10.0,
    half_life_days: float = 60.0,
) -> pd.DataFrame:
    """由席位明细表生成每个 (代码, 上榜日) 一行的 st_* 特征表。

    参数
        seats:          含 代码/上榜日/side/席位代码/营业部名称/上榜原因/买入额/卖出额/净额
        outcomes:       可选，含 代码/上榜日/next_date/gap/intraday/t2_date/ret_o1_o2
                        用于构造严格因果的营业部全历史及 60 日衰减溢价画像：
                        - gap / intraday 在 next_date <= T 时解锁入库
                        - ret_o1_o2 在 t2_date <= T 时解锁入库
        prior_weight:   贝叶斯先验权重
        half_life_days: 指数衰减半衰期（自然日，默认 60 天）
    """
    if seats is None or seats.empty:
        return pd.DataFrame(columns=["代码", "上榜日"] + SEAT_FEATURES)

    d = _dedup_reason_per_stock_day(seats)
    d["is_lhasa"] = _is_lhasa(d["营业部名称"])
    d["is_inst"] = _is_inst(d["营业部名称"])
    d["is_north"] = _is_north(d["营业部名称"])

    buys = d[d["side"] == "buy"].copy()
    sells = d[d["side"] == "sell"].copy()

    # --- 买榜聚合 ---
    buys = buys.sort_values(["代码", "上榜日", "买入额"], ascending=[True, True, False], kind="mergesort")
    buys["_rk"] = buys.groupby(["代码", "上榜日"]).cumcount()
    buys["lhasa_b"] = np.where(buys["is_lhasa"], buys["买入额"], 0.0)
    buys["inst_b"] = np.where(buys["is_inst"], buys["买入额"], 0.0)
    buys["b1"] = np.where(buys["_rk"] == 0, buys["买入额"], 0.0)
    buys["b2"] = np.where(buys["_rk"] == 1, buys["买入额"], 0.0)

    gb = buys.groupby(["代码", "上榜日"], as_index=False).agg(
        buy_sum=("买入额", "sum"),
        lhasa_buy=("lhasa_b", "sum"),
        st_lhasa_buy_cnt=("is_lhasa", "sum"),
        inst_buy=("inst_b", "sum"),
        inst_buy_cnt=("is_inst", "sum"),
        buy1=("b1", "max"),
        buy2=("b2", "max"),
    )

    # --- 卖榜聚合 ---
    sells = sells.sort_values(["代码", "上榜日", "卖出额"], ascending=[True, True, False], kind="mergesort")
    sells["_rk"] = sells.groupby(["代码", "上榜日"]).cumcount()
    sells["lhasa_s"] = np.where(sells["is_lhasa"], sells["卖出额"], 0.0)
    sells["inst_s"] = np.where(sells["is_inst"], sells["卖出额"], 0.0)
    sells["s1"] = np.where(sells["_rk"] == 0, sells["卖出额"], 0.0)

    gs = sells.groupby(["代码", "上榜日"], as_index=False).agg(
        sell_sum=("卖出额", "sum"),
        lhasa_sell=("lhasa_s", "sum"),
        inst_sell=("inst_s", "sum"),
        inst_sell_cnt=("is_inst", "sum"),
        sell1=("s1", "max"),
    )

    # --- 合并唯一席位算做 T / 重叠 / 北向净额 ---
    spec = d[~d["is_inst"] & ~d["is_north"]].copy()
    buy_codes = spec[spec["side"] == "buy"][["代码", "上榜日", "席位代码"]].drop_duplicates()
    sell_codes = spec[spec["side"] == "sell"][["代码", "上榜日", "席位代码"]].drop_duplicates()
    ov = (buy_codes.merge(sell_codes, on=["代码", "上榜日", "席位代码"], how="inner")
          .groupby(["代码", "上榜日"], as_index=False).size()
          .rename(columns={"size": "st_overlap_cnt"}))

    non_lh = d[~d["is_lhasa"]].drop_duplicates(["代码", "上榜日", "席位代码", "营业部名称", "买入额", "卖出额"])
    non_lh["min_bs"] = np.minimum(non_lh["买入额"], non_lh["卖出额"])
    non_lh["sum_bs"] = non_lh["买入额"] + non_lh["卖出额"]
    gt = non_lh.groupby(["代码", "上榜日"], as_index=False).agg(
        t_min=("min_bs", "sum"), t_tot=("sum_bs", "sum")
    )

    north = d[d["is_north"]].drop_duplicates(["代码", "上榜日", "营业部名称", "买入额", "卖出额"])
    north["n_net"] = north["买入额"] - north["卖出额"]
    gn = north.groupby(["代码", "上榜日"], as_index=False)["n_net"].sum()

    keys = d[["代码", "上榜日"]].drop_duplicates()
    out = (keys.merge(gb, on=["代码", "上榜日"], how="left")
               .merge(gs, on=["代码", "上榜日"], how="left")
               .merge(ov, on=["代码", "上榜日"], how="left")
               .merge(gt, on=["代码", "上榜日"], how="left")
               .merge(gn, on=["代码", "上榜日"], how="left"))

    for col in ("buy_sum", "lhasa_buy", "st_lhasa_buy_cnt", "inst_buy", "inst_buy_cnt",
                "buy1", "buy2", "sell_sum", "lhasa_sell", "inst_sell", "inst_sell_cnt",
                "sell1", "st_overlap_cnt", "t_min", "t_tot", "n_net"):
        out[col] = out[col].fillna(0.0)

    tot_amt = (out["buy_sum"] + out["sell_sum"]).replace(0, np.nan)
    bsum = out["buy_sum"].replace(0, np.nan)
    ssum = out["sell_sum"].replace(0, np.nan)

    out["st_lhasa_buy_ratio"] = (out["lhasa_buy"] / bsum).fillna(0.0)
    out["st_lhasa_net_ratio"] = ((out["lhasa_buy"] - out["lhasa_sell"]) / tot_amt).fillna(0.0)
    out["st_inst_buy_ratio"] = (out["inst_buy"] / bsum).fillna(0.0)
    out["st_inst_sell_ratio"] = (out["inst_sell"] / ssum).fillna(0.0)
    out["st_inst_net_yi"] = (out["inst_buy"] - out["inst_sell"]) / 1e8
    out["st_inst_net_cnt"] = out["inst_buy_cnt"] - out["inst_sell_cnt"]
    out["st_north_net_ratio"] = (out["n_net"] / tot_amt).fillna(0.0)
    out["st_buy1_share"] = (out["buy1"] / bsum).fillna(0.0)
    out["st_sell1_share"] = (out["sell1"] / ssum).fillna(0.0)
    out["st_buy1_vs_buy2"] = np.where(out["buy2"] > 0,
                                      np.minimum(out["buy1"] / out["buy2"], 10.0),
                                      np.where(out["buy1"] > 0, 10.0, 1.0))
    out["st_t_trade_ratio"] = np.where(out["t_tot"] > 0, out["t_min"] / out["t_tot"], 0.0)

    buy1_share_map = dict(zip(zip(out["代码"], out["上榜日"]), out["st_buy1_share"]))

    # --- 严格因果的营业部全历史 + 60 日衰减动态画像 + 量化做 T 行为画像 ---
    for c in SEAT_HIST_FEATURES + SEAT_DECAY_FEATURES:
        out[c] = np.nan

    # 1) 席位历史做 T 行为率（仅依赖 < T 的席位明细自身，不需要 outcomes 也可计算！）
    b_beh = buys[(~buys["is_inst"]) & (~buys["is_lhasa"]) & (buys["买入额"] > 0)][
        ["代码", "上榜日", "席位代码", "买入额", "卖出额"]
    ].copy()
    b_beh["is_t"] = ((b_beh["买入额"] > 0) & (b_beh["卖出额"] > 0) &
                     (np.minimum(b_beh["买入额"], b_beh["卖出额"]) / (b_beh["买入额"] + b_beh["卖出额"]) >= 0.15)).astype(float)

    ewm_trate = _DecayedStats(half_life_days=half_life_days)
    beh_rows = []
    for t_ts, day_grp in b_beh.groupby("上榜日", sort=True):
        d_int = _ts_to_day_int(t_ts)
        prior_t, ok_t = ewm_trate.global_prior(d_int, default=0.15, min_w=10.0)
        # 先查询严格 < t 的历史做 T 率
        for code, sub in day_grp.groupby("代码", sort=False):
            w = sub["买入额"].to_numpy(dtype=float)
            ws = w.sum()
            if ws <= 0:
                continue
            vals = np.array([ewm_trate.query(s, d_int, prior_t, 5.0)[0] for s in sub["席位代码"].to_numpy()], dtype=float)
            beh_rows.append({"代码": code, "上榜日": t_ts,
                             "st_buyer_hist_t_rate": float(np.dot(w, vals) / ws) if ok_t else np.nan})
        # 查询完成后才把当日做 T 行为入库（保证当日不影响当日）
        for sc, ist in zip(day_grp["席位代码"].to_numpy(), day_grp["is_t"].to_numpy()):
            ewm_trate.add(sc, d_int, float(ist))

    if beh_rows:
        bdf = pd.DataFrame(beh_rows)
        out = out.drop(columns=["st_buyer_hist_t_rate"]).merge(bdf, on=["代码", "上榜日"], how="left")

    # 2) 基于真实结算日（next_date <= T / t2_date <= T）的收益画像（全历史 + 60日衰减）
    if outcomes is not None and not outcomes.empty:
        oc = outcomes.copy()
        oc["代码"] = oc["代码"].astype(str).str.zfill(6)
        oc["上榜日"] = pd.to_datetime(oc["上榜日"])
        oc["next_date"] = pd.to_datetime(oc["next_date"])
        if "t2_date" in oc.columns:
            oc["t2_date"] = pd.to_datetime(oc["t2_date"])
        else:
            oc["t2_date"] = pd.NaT

        b_spec = buys[(~buys["is_inst"]) & (buys["买入额"] > 0)][
            ["代码", "上榜日", "席位代码", "买入额", "is_lhasa"]
        ].merge(
            oc[["代码", "上榜日", "next_date", "t2_date", "gap", "intraday", "ret_o1_o2"]],
            on=["代码", "上榜日"], how="left",
        )
        s_spec = sells[(~sells["is_inst"]) & (sells["卖出额"] > 0)][
            ["代码", "上榜日", "席位代码", "卖出额"]
        ].copy()

        settle_t1 = b_spec[b_spec["next_date"].notna()].sort_values("next_date", kind="mergesort")
        settle_t2 = b_spec[b_spec["t2_date"].notna() & b_spec["ret_o1_o2"].notna()].sort_values("t2_date", kind="mergesort")
        query_days = sorted(set(b_spec["上榜日"].unique()) | set(s_spec["上榜日"].unique()))

        t1_records = list(zip(
            settle_t1["next_date"].to_numpy(),
            settle_t1["席位代码"].to_numpy(),
            settle_t1["gap"].to_numpy(dtype=float),
            settle_t1["intraday"].to_numpy(dtype=float),
        ))
        t2_records = list(zip(
            settle_t2["t2_date"].to_numpy(),
            settle_t2["席位代码"].to_numpy(),
            settle_t2["ret_o1_o2"].to_numpy(dtype=float),
        ))

        # 全历史无衰减累积器（保持旧特征完全兼容）
        cnt_t1: dict[str, int] = defaultdict(int)
        sum_gap: dict[str, float] = defaultdict(float)
        sum_intra: dict[str, float] = defaultdict(float)
        cnt_t2: dict[str, int] = defaultdict(int)
        sum_o1o2: dict[str, float] = defaultdict(float)
        g_cnt1, g_sum_gap, g_sum_intra, g_cnt2, g_sum_o1o2 = 0, 0.0, 0.0, 0, 0.0

        # 60 日指数衰减累积器（捕获近 2-3 个月真实活跃游资/量化风格）
        ewm_gap = _DecayedStats(half_life_days=half_life_days)
        ewm_intra = _DecayedStats(half_life_days=half_life_days)
        ewm_o1o2 = _DecayedStats(half_life_days=half_life_days)
        ewm_pw = min(prior_weight, 5.0)  # 衰减有效权重偏小，先验收缩系数适配为 5.0

        p1, p2 = 0, 0
        n1, n2 = len(t1_records), len(t2_records)
        by_qday_b = {dt: grp for dt, grp in b_spec.groupby("上榜日", sort=False)}
        by_qday_s = {dt: grp for dt, grp in s_spec.groupby("上榜日", sort=False)}
        hist_rows = []
        sell_rows = []

        for t in query_days:
            d_int = _ts_to_day_int(t)

            # 仅入账 <= t 已结算的真实结果（绝不含上榜日 == t 自身的未来结果）
            while p1 < n1 and t1_records[p1][0] <= t:
                nd, sc, gp, it = t1_records[p1]
                if np.isfinite(gp) and np.isfinite(it):
                    nd_int = _ts_to_day_int(nd)
                    cnt_t1[sc] += 1
                    sum_gap[sc] += gp
                    sum_intra[sc] += it
                    g_cnt1 += 1
                    g_sum_gap += gp
                    g_sum_intra += it
                    ewm_gap.add(sc, nd_int, gp)
                    ewm_intra.add(sc, nd_int, it)
                p1 += 1

            while p2 < n2 and t2_records[p2][0] <= t:
                t2d, sc, r12 = t2_records[p2]
                if np.isfinite(r12):
                    t2_int = _ts_to_day_int(t2d)
                    cnt_t2[sc] += 1
                    sum_o1o2[sc] += r12
                    g_cnt2 += 1
                    g_sum_o1o2 += r12
                    ewm_o1o2.add(sc, t2_int, r12)
                p2 += 1

            prior_gap = (g_sum_gap / g_cnt1) if g_cnt1 >= 20 else 0.0
            prior_intra = (g_sum_intra / g_cnt1) if g_cnt1 >= 20 else 0.0
            prior_o1o2 = (g_sum_o1o2 / g_cnt2) if g_cnt2 >= 20 else -0.8

            ep_gap, ok_eg = ewm_gap.global_prior(d_int, prior_gap, min_w=12.0)
            ep_intra, ok_ei = ewm_intra.global_prior(d_int, prior_intra, min_w=12.0)
            ep_o1o2, ok_eo = ewm_o1o2.global_prior(d_int, prior_o1o2, min_w=12.0)

            day_b = by_qday_b.get(t)
            if day_b is not None:
                for code, sub in day_b.groupby("代码", sort=False):
                    w = sub["买入额"].to_numpy(dtype=float)
                    w_sum = w.sum()
                    if w_sum <= 0:
                        continue
                    scs = sub["席位代码"].to_numpy()
                    is_lh = sub["is_lhasa"].to_numpy(dtype=bool)

                    c1_arr = np.array([cnt_t1[s] for s in scs], dtype=float)
                    sg_arr = np.array([sum_gap[s] for s in scs], dtype=float)
                    si_arr = np.array([sum_intra[s] for s in scs], dtype=float)
                    c2_arr = np.array([cnt_t2[s] for s in scs], dtype=float)
                    so_arr = np.array([sum_o1o2[s] for s in scs], dtype=float)

                    bg = (sg_arr + prior_weight * prior_gap) / (c1_arr + prior_weight)
                    bi = (si_arr + prior_weight * prior_intra) / (c1_arr + prior_weight)
                    bo = (so_arr + prior_weight * prior_o1o2) / (c2_arr + prior_weight)

                    eg_arr = np.array([ewm_gap.query(s, d_int, ep_gap, ewm_pw)[0] for s in scs], dtype=float)
                    ei_arr = np.array([ewm_intra.query(s, d_int, ep_intra, ewm_pw)[0] for s in scs], dtype=float)
                    eo_arr = np.array([ewm_o1o2.query(s, d_int, ep_o1o2, ewm_pw)[0] for s in scs], dtype=float)
                    ew_arr = np.array([ewm_intra.query(s, d_int, ep_intra, ewm_pw)[1] for s in scs], dtype=float)

                    # 一日游砸盘席位资金占比（仅统计非拉萨且有足够近期样本的砸盘席位）
                    is_dump = (~is_lh) & (ew_arr >= 1.5) & (ei_arr < -1.0)
                    dump_ratio = float(w[is_dump].sum() / w_sum) if ok_ei else np.nan

                    # 多强席位均衡合力度：多位非拉萨席位近期正期望且不一家独大
                    non_lh_mask = ~is_lh
                    if ok_eo and non_lh_mask.any():
                        strong_ratio = float(((eo_arr > 0.0) & non_lh_mask).sum() / non_lh_mask.sum())
                        b1_sh = float(buy1_share_map.get((code, t), 0.5))
                        synergy = strong_ratio * max(0.0, 1.0 - b1_sh)
                    else:
                        synergy = np.nan

                    hist_rows.append({
                        "代码": code,
                        "上榜日": t,
                        "st_buyer_hist_gap": float(np.dot(w, bg) / w_sum) if g_cnt1 >= 20 else np.nan,
                        "st_buyer_hist_intra": float(np.dot(w, bi) / w_sum) if g_cnt1 >= 20 else np.nan,
                        "st_buyer_hist_o1o2": float(np.dot(w, bo) / w_sum) if g_cnt2 >= 20 else np.nan,
                        "st_buyer_active_n": float(np.log1p(np.dot(w, c1_arr) / w_sum)),
                        "st_buyer_ewm_gap": float(np.dot(w, eg_arr) / w_sum) if ok_eg else np.nan,
                        "st_buyer_ewm_intra": float(np.dot(w, ei_arr) / w_sum) if ok_ei else np.nan,
                        "st_buyer_ewm_o1o2": float(np.dot(w, eo_arr) / w_sum) if ok_eo else np.nan,
                        "st_buyer_dump_ratio": dump_ratio,
                        "st_strong_synergy": synergy,
                    })

            day_s = by_qday_s.get(t)
            if day_s is not None and ok_ei:
                for code, sub in day_s.groupby("代码", sort=False):
                    w = sub["卖出额"].to_numpy(dtype=float)
                    w_sum = w.sum()
                    if w_sum <= 0:
                        continue
                    scs = sub["席位代码"].to_numpy()
                    si_arr = np.array([ewm_intra.query(s, d_int, ep_intra, ewm_pw)[0] for s in scs], dtype=float)
                    sell_rows.append({
                        "代码": code,
                        "上榜日": t,
                        "st_seller_ewm_intra": float(np.dot(w, si_arr) / w_sum),
                    })

        if hist_rows:
            hdf = pd.DataFrame(hist_rows)
            drop_cols = [c for c in hdf.columns if c not in ("代码", "上榜日")]
            out = out.drop(columns=drop_cols).merge(hdf, on=["代码", "上榜日"], how="left")
        if sell_rows:
            sdf = pd.DataFrame(sell_rows)
            out = out.drop(columns=["st_seller_ewm_intra"]).merge(sdf, on=["代码", "上榜日"], how="left")

    return out[["代码", "上榜日"] + SEAT_FEATURES].sort_values(["上榜日", "代码"]).reset_index(drop=True)
