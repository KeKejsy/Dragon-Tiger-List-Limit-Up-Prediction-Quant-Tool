"""板块梯队共振、龙头身位与严格因果动态题材共振特征（sec_* / peer_*）+ T+1 09:25 竞价板块快照。

三大核心模块（全部严格零未来函数）
    1. 官方行业留一法共振（sec_*，11 维，T 日收盘可得）：
       - 使用东财二级官方行业（148 个行业，含历史退市股，无幸存者偏差与事后概念追授偏差）。
       - 当日行业收益、涨停助攻家数、跌停家数一律采用「留一法（排除本股自身）」，
         防止小行业内个股自身涨停污染行业强度。
       - 同步刻画本行业昨日涨停股今日赚钱效应、行业 5 日动量、本股是否行业最高连板龙头。
    2. 过去 60 日收益率相关性动态题材共振（peer_*，4 维，T 日收盘可得）：
       - 严格只用 [t-60, t-1]（绝不含 T 日自身！）的个股日收益矩阵计算皮尔逊相关系数，
         为每只上榜股动态匹配当下最相关的前 15 只隐性题材同行（corr >= 0.30），
         自动捕获当时市场正在炒作的主线概念（如低空经济/AI/机器人），零静态标签泄漏。
    3. T+1 09:25 实时全主板与同行业竞价快照（t1_sec_* / t1_mkt_all_*，7 维，仅用于 09:25 二阶段重打分）：
       - 09:25:05 集合竞价结束时，全主板 3,250 只股票的开盘价已全部揭晓。
       - 区分「全行业/全市场暴跌带崩的个股低开」与「板块高开走强下的单股错杀低开」。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SECTOR_STATIC_FEATURES = [
    "sec_n_stocks",       # 同二级行业当日活跃主板股数
    "sec_ret_mean",       # 留一法同行业平均涨幅（排除自身）
    "sec_excess_ret",     # 本股涨幅 - 留一法行业均值（行业内超额强弱）
    "sec_zt_cnt",         # 同行业其余股票当日涨停助攻家数
    "sec_zt_ratio",       # 同行业其余股票当日涨停占比
    "sec_dt_cnt",         # 同行业其余股票当日跌停核按钮家数
    "sec_broke_rate",     # 同行业当日炸板率
    "sec_prev_zt_ret",    # 本行业昨日涨停股今日平均涨幅（板块接力赚钱效应）
    "sec_ret_5d",         # 本行业近 5 日累计收益（板块主线持续性）
    "sec_is_leader",      # 本股是否为同行业当日最高连板龙头（且收盘涨停）
    "sec_streak_gap",     # 本股连板数 - 同行业最高连板数（0=龙一，<0=后排跟风）
]

PEER_CORR_FEATURES = [
    "peer_corr_ret",      # 过去60日最相关前15只隐性题材同行今日加权平均涨幅
    "peer_corr_zt_cnt",   # 动态题材同行今日涨停助攻家数
    "peer_corr_dt_cnt",   # 动态题材同行今日跌停家数
    "peer_corr_excess",   # 本股今日涨幅 - 动态题材同行均涨幅
]

SECTOR_FEATURES = SECTOR_STATIC_FEATURES + PEER_CORR_FEATURES

T1_SECTOR_AUCTION_FEATURES = [
    "t1_mkt_all_gap_mean",   # T+1 09:25 全主板 3250 只股票平均开盘跳空（%）
    "t1_mkt_all_zt_open",    # T+1 09:25 全主板一字涨停开盘家数
    "t1_mkt_all_dt_open",    # T+1 09:25 全主板一字跌停开盘家数
    "t1_sec_gap_mean",       # T+1 09:25 留一法同行业其余股票平均开盘跳空（%）
    "t1_sec_zt_open_cnt",    # T+1 09:25 同行业其余股票一字涨停助攻家数
    "t1_sec_rel_gap",        # 本股 T+1 09:25 开盘跳空 - 同行业均跳空（%）
    "t1_peer_gap_mean",      # 过去60日动态题材同行 T+1 09:25 平均开盘跳空（%）
]


def build_industry_features(
    stock_panel: pd.DataFrame,
    sector_map: pd.DataFrame,
    target_keys: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """由全主板逐日原子面板 + 官方行业表计算留一法行业共振与龙头身位特征（sec_*）。

    参数
        stock_panel: 每行一个 (code, date)，含 ret / is_zt / is_dt / is_broke / streak / prev_zt
        sector_map:  含 代码 / 行业
        target_keys: 可选，含 (代码, 上榜日)，若提供则只返回目标行的特征
    """
    if stock_panel.empty:
        return pd.DataFrame(columns=["代码", "上榜日"] + SECTOR_STATIC_FEATURES)

    smap = sector_map[["代码", "行业"]].copy()
    smap["代码"] = smap["代码"].astype(str).str.zfill(6)
    smap["行业"] = smap["行业"].fillna("").astype(str).str.strip()
    smap = smap.drop_duplicates("代码")

    p = stock_panel.copy()
    p["代码"] = p["code"].astype(str).str.zfill(6)
    p["上榜日"] = pd.to_datetime(p["date"])
    p = p.merge(smap, on="代码", how="left")
    p["行业"] = p["行业"].fillna("").replace("", "_UNKNOWN_")

    p["pzt_ret"] = np.where(p["prev_zt"] == 1, p["ret"], np.nan)

    # 行业-交易日级聚合
    sec_day = p.groupby(["上榜日", "行业"], as_index=False).agg(
        sec_n_stocks=("ret", "size"),
        ret_sum=("ret", "sum"),
        zt_sum=("is_zt", "sum"),
        dt_sum=("is_dt", "sum"),
        broke_sum=("is_broke", "sum"),
        sec_max_streak=("streak", "max"),
        sec_prev_zt_ret=("pzt_ret", "mean"),
    )
    sec_day["sec_raw_mean"] = sec_day["ret_sum"] / sec_day["sec_n_stocks"].clip(lower=1)
    touched = sec_day["zt_sum"] + sec_day["broke_sum"]
    sec_day["sec_broke_rate"] = np.where(touched > 0, sec_day["broke_sum"] / touched, 0.0)

    # 行业近 5 日累计收益（严格向后滚动，无未来函数）
    sec_day = sec_day.sort_values(["行业", "上榜日"]).reset_index(drop=True)
    sec_day["_g1"] = 1.0 + sec_day["sec_raw_mean"].fillna(0.0).clip(-0.15, 0.15)
    sec_day["_idx"] = sec_day.groupby("行业")["_g1"].cumprod()
    sec_day["sec_ret_5d"] = sec_day["_idx"] / sec_day.groupby("行业")["_idx"].shift(5) - 1.0
    sec_day = sec_day.drop(columns=["_g1", "_idx"])

    if target_keys is not None:
        tk = target_keys[["代码", "上榜日"]].drop_duplicates().copy()
        tk["代码"] = tk["代码"].astype(str).str.zfill(6)
        tk["上榜日"] = pd.to_datetime(tk["上榜日"])
        base = tk.merge(
            p[["代码", "上榜日", "行业", "ret", "is_zt", "is_dt", "streak"]],
            on=["代码", "上榜日"], how="left",
        )
    else:
        base = p[["代码", "上榜日", "行业", "ret", "is_zt", "is_dt", "streak"]].copy()

    out = base.merge(sec_day, on=["上榜日", "行业"], how="left")

    # 留一法排除自身：防止小行业内本股涨停自己污染行业强度
    n_other = (out["sec_n_stocks"] - 1.0).clip(lower=0.0)
    out["sec_ret_mean"] = np.where(
        n_other >= 1.0,
        (out["ret_sum"] - out["ret"].fillna(0.0)) / n_other.replace(0, np.nan),
        np.nan,
    )
    out["sec_excess_ret"] = out["ret"] - out["sec_ret_mean"]
    out["sec_zt_cnt"] = np.maximum(out["zt_sum"] - out["is_zt"].fillna(0.0), 0.0)
    out["sec_zt_ratio"] = np.where(n_other >= 1.0, out["sec_zt_cnt"] / n_other.replace(0, np.nan), 0.0)
    out["sec_dt_cnt"] = np.maximum(out["dt_sum"] - out["is_dt"].fillna(0.0), 0.0)
    out["sec_is_leader"] = ((out["is_zt"] == 1) & (out["streak"] >= out["sec_max_streak"]) & (out["sec_max_streak"] >= 1)).astype(float)
    out["sec_streak_gap"] = out["streak"] - out["sec_max_streak"]

    # 无行业映射的股票置空行业统计（不混入 _UNKNOWN_ 伪行业）
    unk = out["行业"] == "_UNKNOWN_"
    for c in SECTOR_STATIC_FEATURES:
        out.loc[unk, c] = np.nan

    return out[["代码", "上榜日"] + SECTOR_STATIC_FEATURES].sort_values(["上榜日", "代码"]).reset_index(drop=True)


def build_peer_corr_and_t1_auction(
    stock_panel: pd.DataFrame,
    sector_map: pd.DataFrame,
    target_keys: pd.DataFrame,
    window: int = 60,
    min_obs: int = 25,
    top_k: int = 15,
    min_corr: float = 0.30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """同时计算：
    1) 过去 window 个交易日（严格 [t-window, t-1]，不含当日）收益率相关性的动态题材同行共振（peer_*）
    2) T+1 09:25 全主板/同行业/动态题材同行竞价快照（t1_*，仅供 09:25 实时模型使用，绝不进 T 日特征）

    参数
        stock_panel: 含 code / date / ret / is_zt / is_dt / next_gap / next_open_zt / next_open_dt
        sector_map:  含 代码 / 行业
        target_keys: 含 代码 / 上榜日
    """
    tk = target_keys[["代码", "上榜日"]].drop_duplicates().copy()
    tk["代码"] = tk["代码"].astype(str).str.zfill(6)
    tk["上榜日"] = pd.to_datetime(tk["上榜日"])

    if stock_panel.empty or tk.empty:
        return (
            pd.DataFrame(columns=["代码", "上榜日"] + PEER_CORR_FEATURES),
            pd.DataFrame(columns=["代码", "上榜日"] + T1_SECTOR_AUCTION_FEATURES),
        )

    p = stock_panel.copy()
    p["code"] = p["code"].astype(str).str.zfill(6)
    p["date"] = pd.to_datetime(p["date"])

    # 构建 (T_days, N_stocks) 密集 float32 矩阵（3250 x 1700 仅约 22 MB）
    dates = [pd.Timestamp(x).normalize() for x in np.sort(p["date"].unique())]
    codes = np.sort(p["code"].unique())
    date_to_i = {d: i for i, d in enumerate(dates)}
    code_to_j = {c: j for j, c in enumerate(codes)}
    T, N = len(dates), len(codes)

    di = p["date"].dt.normalize().map(date_to_i).to_numpy(dtype=np.int32)
    cj = p["code"].map(code_to_j).to_numpy(dtype=np.int32)

    ret_mat = np.full((T, N), np.nan, dtype=np.float32)
    zt_mat = np.zeros((T, N), dtype=np.float32)
    dt_mat = np.zeros((T, N), dtype=np.float32)
    ngap_mat = np.full((T, N), np.nan, dtype=np.float32)
    nzt_mat = np.zeros((T, N), dtype=np.float32)
    ndt_mat = np.zeros((T, N), dtype=np.float32)

    ret_mat[di, cj] = p["ret"].to_numpy(dtype=np.float32)
    zt_mat[di, cj] = p["is_zt"].to_numpy(dtype=np.float32)
    dt_mat[di, cj] = p["is_dt"].to_numpy(dtype=np.float32)
    if "next_gap" in p.columns:
        ngap_mat[di, cj] = p["next_gap"].to_numpy(dtype=np.float32)
        nzt_mat[di, cj] = p["next_open_zt"].to_numpy(dtype=np.float32)
        ndt_mat[di, cj] = p["next_open_dt"].to_numpy(dtype=np.float32)

    # 行业索引数组（供 T+1 09:25 留一法行业竞价快速向量化计算）
    smap = sector_map.drop_duplicates("代码").set_index(sector_map["代码"].astype(str).str.zfill(6))["行业"].to_dict()
    sec_names = np.array([smap.get(c, "") for c in codes], dtype=object)

    # 按交易日遍历目标样本
    tk_by_day = {dt: grp["代码"].to_numpy() for dt, grp in tk.groupby("上榜日", sort=True)}

    peer_rows: list[dict] = []
    t1_rows: list[dict] = []

    for dt, day_codes in tk_by_day.items():
        t = date_to_i.get(pd.Timestamp(dt).normalize())
        if t is None:
            continue
        valid_js = [code_to_j[c] for c in day_codes if c in code_to_j]
        valid_cs = [c for c in day_codes if c in code_to_j]
        if not valid_js:
            continue
        q_idx = np.array(valid_js, dtype=np.int32)

        # --- 1) 全主板与行业 T+1 09:25 竞价统计（09:25:05 已知）---
        g_t1 = ngap_mat[t]
        g_fin = np.isfinite(g_t1)
        mkt_gap_mean = float(np.nanmean(g_t1)) if g_fin.any() else np.nan
        mkt_zt_open = float(np.sum(nzt_mat[t]))
        mkt_dt_open = float(np.sum(ndt_mat[t]))

        # 按行业汇总当日 T+1 竞价
        sec_gap_sum: dict[str, float] = {}
        sec_gap_cnt: dict[str, int] = {}
        sec_zt_sum: dict[str, float] = {}
        for j in np.flatnonzero(g_fin):
            sn = sec_names[j]
            if not sn:
                continue
            sec_gap_sum[sn] = sec_gap_sum.get(sn, 0.0) + float(g_t1[j])
            sec_gap_cnt[sn] = sec_gap_cnt.get(sn, 0) + 1
            sec_zt_sum[sn] = sec_zt_sum.get(sn, 0.0) + float(nzt_mat[t, j])

        # --- 2) 严格因果 [t-window, t-1] 相关系数矩阵（只算目标股 x 全市场）---
        has_win = t >= min_obs
        if has_win:
            w_start = max(0, t - window)
            W = ret_mat[w_start:t]  # 严格 < t，绝不含当日！
            mask = np.isfinite(W)
            cnt = mask.sum(axis=0).astype(np.float32)
            good_col = cnt >= min_obs

            W0 = np.where(mask, W, 0.0)
            mu = np.where(cnt > 0, W0.sum(axis=0) / np.maximum(cnt, 1.0), 0.0)
            Xc = np.where(mask, W - mu[None, :], 0.0)
            ss = np.sum(Xc * Xc, axis=0)
            std = np.sqrt(np.maximum(ss, 1e-12))
            Z = np.where(good_col[None, :] & (std[None, :] > 1e-6), Xc / std[None, :], 0.0)

            # (K_q, N) 相关系数矩阵：由于已按 L2 范数归一化，点积即近似皮尔逊相关
            corr_mat = Z[:, q_idx].T @ Z  # float32, shape (len(q_idx), N)
        else:
            corr_mat = None

        r_today = ret_mat[t]
        zt_today = zt_mat[t]
        dt_today = dt_mat[t]

        for row_i, (code, j) in enumerate(zip(valid_cs, valid_js)):
            # 动态题材同行特征
            p_ret = np.nan
            p_zt = np.nan
            p_dt = np.nan
            p_ex = np.nan
            p_t1_gap = np.nan

            if corr_mat is not None and good_col[j]:
                c_vec = corr_mat[row_i].copy()
                c_vec[j] = -2.0  # 排除自身
                # 取相关度最高的前 top_k 且 >= min_corr
                if N > top_k:
                    top_idx = np.argpartition(c_vec, -top_k)[-top_k:]
                else:
                    top_idx = np.arange(N)
                top_corr = c_vec[top_idx]
                keep = top_corr >= min_corr
                if keep.any():
                    pj = top_idx[keep]
                    pw = top_corr[keep]
                    pr = r_today[pj]
                    fin_r = np.isfinite(pr)
                    if fin_r.any():
                        w_use = pw[fin_r]
                        p_ret = float(np.dot(w_use, pr[fin_r]) / w_use.sum())
                        p_zt = float(np.sum(zt_today[pj[fin_r]]))
                        p_dt = float(np.sum(dt_today[pj[fin_r]]))
                        if np.isfinite(r_today[j]):
                            p_ex = float(r_today[j]) - p_ret
                    pg = g_t1[pj]
                    fin_g = np.isfinite(pg)
                    if fin_g.any():
                        wg = pw[fin_g]
                        p_t1_gap = float(np.dot(wg, pg[fin_g]) / wg.sum())

            peer_rows.append({
                "代码": code,
                "上榜日": dt,
                "peer_corr_ret": p_ret,
                "peer_corr_zt_cnt": p_zt,
                "peer_corr_dt_cnt": p_dt,
                "peer_corr_excess": p_ex,
            })

            # 同行业留一法 T+1 09:25 竞价特征
            sn = sec_names[j]
            self_g = float(g_t1[j]) if np.isfinite(g_t1[j]) else np.nan
            if sn and sn in sec_gap_cnt:
                n_s = sec_gap_cnt[sn] - (1 if np.isfinite(self_g) else 0)
                if n_s >= 1:
                    s_gap = (sec_gap_sum[sn] - (self_g if np.isfinite(self_g) else 0.0)) / n_s
                    s_zt = max(sec_zt_sum[sn] - float(nzt_mat[t, j]), 0.0)
                    s_rel = (self_g - s_gap) if np.isfinite(self_g) else np.nan
                else:
                    s_gap, s_zt, s_rel = np.nan, 0.0, np.nan
            else:
                s_gap, s_zt, s_rel = np.nan, np.nan, np.nan

            t1_rows.append({
                "代码": code,
                "上榜日": dt,
                "t1_mkt_all_gap_mean": mkt_gap_mean,
                "t1_mkt_all_zt_open": mkt_zt_open,
                "t1_mkt_all_dt_open": mkt_dt_open,
                "t1_sec_gap_mean": s_gap,
                "t1_sec_zt_open_cnt": s_zt,
                "t1_sec_rel_gap": s_rel,
                "t1_peer_gap_mean": p_t1_gap,
            })

    peer_df = pd.DataFrame(peer_rows).sort_values(["上榜日", "代码"]).reset_index(drop=True)
    t1_df = pd.DataFrame(t1_rows).sort_values(["上榜日", "代码"]).reset_index(drop=True)
    return peer_df, t1_df
