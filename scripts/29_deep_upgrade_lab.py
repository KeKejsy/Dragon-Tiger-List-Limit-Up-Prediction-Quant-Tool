"""Step 29: 深度策略与算法升级实验台（09:25 竞价感知 + 板块/衰减席位 + 择时选股解耦 + 季度异质集成 + 滚动校准 + causal_trail）。

核心升级清单（全部严格零未来函数、100% 纯净非 ST 主板池）
    1. 特征升级（66 -> 109 -> 138 T日特征 + 17 实时 09:25 竞价特征）：
       - 新增 7 维中期市场趋势与量能水位（r_mkt_ret_5d/20d, r_mkt_ma20_dev, r_mkt_amt_ratio5/20 等）
       - 新增 7 维 60 日指数衰减席位画像 + 量化做 T 率 + 砸盘占比 + 多强席位合力
       - 新增 15 维留一法官方行业共振 + 龙头身位 + 60 日收益率相关性动态题材共振
       - 新增 14 维日内截面百分位（xs_*）
       - 新增 17 维 09:25:05 实时竞价快照（个股/龙虎榜/全主板3250股/同行业留一法/动态题材同行）
    2. 算法升级：
       - 季度滚动重训（2022Q1~2026Q4 共 20 折，每折训练截止留 10 交易日 embargo；
         2022 年 4 折仅作 OOS 滚动校准预热，正式评估口径严格对齐 2023~2026 四年！）
       - 指数时间衰减权重（半衰期 540 天 ≈ 1.5 年），专门对抗 2025-2026 生态漂移
       - 择时与选股解耦：
           * M_timing（日级训练，1 行/天，LGBM + Ridge 集成，预测当日低吸池整体正期望）
           * M_stock（纯个股/板块/席位特征 + 当日去均值超额目标，LGB-LambdaRank + LGB-Huber + HGB + Ridge 四模型异质集成）
           * M_joint（09:25 全维异质集成：LGB-Cls + HGB-Cls + Logistic + LGB-Huber）
       - 严格因果滚动校准（每季度只用 < 当季起点 的过往 OOS 预测拟合 Isotonic 与滚动分位阈值）
    3. 策略与出场升级：
       - causal_trail 100% 因果出场：T+1 收盘封涨停或 T+2 09:35 封涨停则持有至 T+2 收盘，
         若 T+2 收盘仍封涨停则顺延至 T+3 开盘卖出；其余于 T+2 09:30-10:00 均价卖出；
         T+2 一字跌停锁死自动顺延 T+3 开盘。
       - 真实资金槽位占资组合模拟（按 T+1 买入日 -> 实际卖出日锁定槽位，报告 CAGR / Sharpe / 组合 MDD），
         并同步做 50bp 冲击成本与 09:35 延迟成交压力测试。
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.build import available_features  # noqa: E402
from src.features.intraday import INTRADAY_FEATURES  # noqa: E402
from src.features.regime_mkt import MARKET_REGIME_COLS, REGIME_MKT_FEATURES, attach_regime_features  # noqa: E402
from src.features.seats import SEAT_DECAY_FEATURES, SEAT_FEATURES, SEAT_HIST_FEATURES, SEAT_STATIC_FEATURES  # noqa: E402
from src.features.sector import PEER_CORR_FEATURES, SECTOR_FEATURES, SECTOR_STATIC_FEATURES, T1_SECTOR_AUCTION_FEATURES  # noqa: E402
from src.labels.limit_price import TOL  # noqa: E402
from src.models.rank import build_query, seed_params  # noqa: E402

PROC = ROOT / "data/processed"
RAW_DAILY = ROOT / "data/raw/daily"
OUT_REPORT = PROC / "lab29_deep_upgrade_report.txt"
OUT_JSON = PROC / "lab29_results.json"
OUT_OOS = PROC / "lab29_oos_predictions.parquet"

EMBARGO = 10
COST = 0.003
HALF_LIFE_DAYS = 540.0  # 1.5 年指数衰减半衰期

ANNUAL_FOLDS = [
    ("2022-12-31", "2023-01-01", "2023-12-31"),
    ("2023-12-31", "2024-01-01", "2024-12-31"),
    ("2024-12-31", "2025-01-01", "2025-12-31"),
    ("2025-12-31", "2026-01-01", "2026-12-31"),
]


def make_quarterly_folds(start_year: int = 2022, end_year: int = 2026) -> list[tuple[str, str, str]]:
    q_bounds = [
        ("01-01", "03-31"),
        ("04-01", "06-30"),
        ("07-01", "09-30"),
        ("10-01", "12-31"),
    ]
    folds = []
    for y in range(start_year, end_year + 1):
        for qi, (s_md, e_md) in enumerate(q_bounds):
            te_s = f"{y}-{s_md}"
            te_e = f"{y}-{e_md}"
            tr_end = str((pd.Timestamp(te_s) - pd.Timedelta(days=1)).date())
            folds.append((tr_end, te_s, te_e))
    return folds


QUARTERLY_FOLDS = make_quarterly_folds(2022, 2026)

# 原始阶段二旧特征列表（用于精确消融对照）
OLD_REGIME_COLS = [
    "r_mkt_eq_ret", "r_mkt_amt_ret", "r_zt_count", "r_dt_count", "r_zt_ratio",
    "r_broke_rate", "r_max_streak", "r_n_streak_2plus", "r_prev_zt_open_prem",
    "r_prev_zt_ret", "r_prev_broken_ret", "r_prev_zt_ret_ma3", "r_prev_zt_ret_chg3",
    "r_excess_ret_1",
]
NEW_TREND_COLS = [c for c in REGIME_MKT_FEATURES if c not in OLD_REGIME_COLS]
OLD_SEAT_COLS = SEAT_STATIC_FEATURES + SEAT_HIST_FEATURES

PARAMS_LGB_CLS = seed_params(dict(
    objective="binary", metric="auc", learning_rate=0.02,
    num_leaves=15, min_data_in_leaf=120, feature_fraction=0.60,
    bagging_fraction=0.75, bagging_freq=5, lambda_l2=15.0,
    verbose=-1, num_threads=4,
))
PARAMS_LGB_REG = seed_params(dict(
    objective="huber", alpha=3.0, metric="mae", learning_rate=0.02,
    num_leaves=15, min_data_in_leaf=120, feature_fraction=0.60,
    bagging_fraction=0.75, bagging_freq=5, lambda_l2=15.0,
    verbose=-1, num_threads=4,
))
PARAMS_LGB_RANK = seed_params(dict(
    objective="lambdarank", metric="ndcg", ndcg_eval_at=[3],
    learning_rate=0.02, num_leaves=15, min_data_in_leaf=80,
    feature_fraction=0.60, bagging_fraction=0.75, bagging_freq=5,
    lambda_l2=15.0, lambdarank_truncation_level=5,
    verbose=-1, num_threads=4,
))
PARAMS_LGB_TIMING = seed_params(dict(
    objective="binary", metric="auc", learning_rate=0.02,
    num_leaves=7, max_depth=3, min_data_in_leaf=40,
    feature_fraction=0.70, bagging_fraction=0.80, bagging_freq=3,
    lambda_l2=20.0, verbose=-1, num_threads=4,
))
PARAMS_OLD_28 = seed_params(dict(
    objective="binary", metric="auc", learning_rate=0.03,
    num_leaves=31, min_data_in_leaf=80, feature_fraction=0.75,
    bagging_fraction=0.80, bagging_freq=5, lambda_l2=5.0,
    verbose=-1, num_threads=4,
))


def _lu(pre: np.ndarray, r: float = 0.10) -> np.ndarray:
    return np.floor(pre * (1.0 + r) * 100.0 + 0.5 + 1e-8) / 100.0


def _ld(pre: np.ndarray, r: float = 0.10) -> np.ndarray:
    return np.floor(pre * (1.0 - r) * 100.0 + 0.5 + 1e-8) / 100.0


def _decay_weights(dates: pd.Series, cutoff: np.datetime64, half_life: float = HALF_LIFE_DAYS) -> np.ndarray:
    days_ago = np.maximum((cutoff - dates.to_numpy()).astype("timedelta64[D]").astype(float), 0.0)
    return np.exp(-np.log(2.0) * days_ago / half_life)


def assemble_master(log: list[str]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    df = pd.read_parquet(PROC / "dataset_v1.parquet")
    df["代码"] = df["代码"].astype(str).str.zfill(6)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    df = df[df["y_limit"].notna()].sort_values(["上榜日", "代码"]).reset_index(drop=True)

    base_feats = [
        c for c in available_features(df)
        if not c.startswith("y_") and c not in ("ret_t1", "gap", "intraday", "y_open_profit", "can_buy")
    ]

    for fn, cols in [
        ("intraday_features.parquet", INTRADAY_FEATURES),
        ("seat_features.parquet", SEAT_FEATURES),
        ("sector_features.parquet", SECTOR_FEATURES),
        ("sector_t1_auction.parquet", T1_SECTOR_AUCTION_FEATURES),
    ]:
        sub = pd.read_parquet(PROC / fn)
        sub["代码"] = sub["代码"].astype(str).str.zfill(6)
        sub["上榜日"] = pd.to_datetime(sub["上榜日"])
        df = df.merge(sub[["代码", "上榜日"] + cols], on=["代码", "上榜日"], how="left")

    df = attach_regime_features(df, pd.read_parquet(PROC / "mkt_sentiment.parquet"))

    # 精确剔除隐性历史 ST（先剔「非ST、*ST」再匹配 ST|12%）
    r_str = df["reason_all"].astype(str) if "reason_all" in df.columns else df["上榜原因"].astype(str)
    r_clean = r_str.str.replace("非ST、*ST", "", regex=False).str.replace("非ST", "", regex=False)
    df["st_reason"] = r_clean.str.contains(r"ST|12%", case=False, na=False).astype(int)

    mexec = pd.read_parquet(PROC / "minute_exec_prices.parquet")
    mexec["code"] = mexec["code"].astype(str).str.zfill(6)
    mexec["date"] = pd.to_datetime(mexec["date"])
    mexec_by_code = {k: g.set_index("date") for k, g in mexec.groupby("code", sort=False)}

    parts = []
    for code in sorted(df["代码"].unique()):
        fp = RAW_DAILY / f"{code}.parquet"
        if not fp.exists() or code not in mexec_by_code:
            continue
        d = pd.read_parquet(fp, columns=["date", "open", "high", "low", "close", "preclose"])
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        for col in ("open", "high", "low", "close", "preclose"):
            d[col] = pd.to_numeric(d[col], errors="coerce")
        d = d.join(mexec_by_code[code], on="date", how="left")

        pre_np = d["preclose"].to_numpy(float)
        lp5, ld5 = _lu(pre_np, 0.05), _ld(pre_np, 0.05)
        yizi_5 = (d["open"] == d["close"]) & (d["high"] == d["low"]) & (d["date"] < "2026-07-06") & (
            ((d["close"] - lp5).abs() <= TOL) | ((d["close"] - ld5).abs() <= TOL)
        )
        max60 = pd.concat([(d["high"] / d["preclose"] - 1.0).abs(),
                           (d["low"] / d["preclose"] - 1.0).abs()], axis=1).max(axis=1).rolling(60, min_periods=25).max()
        hist_st = ((max60 <= 0.053) & (d["date"] < "2026-07-06")) | pd.Series(yizi_5).rolling(30, min_periods=1).max().astype(bool)
        st_t0_or_t1 = hist_st | hist_st.shift(-1).fillna(False)

        d1, d2, d3 = d["date"].shift(-1), d["date"].shift(-2), d["date"].shift(-3)
        o1, h1, c1, pc1 = (d[k].shift(-1) for k in ("open", "high", "close", "preclose"))
        o2, h2, c2, pc2 = (d[k].shift(-2) for k in ("open", "high", "close", "preclose"))
        o3, pc3 = d["open"].shift(-3), d["preclose"].shift(-3)

        p0930_1 = d["px_0930_open"].shift(-1)
        p0935_1 = d["px_0935_close"].shift(-1)
        p0935_2 = d["px_0935_close"].shift(-2)
        vw10_2 = d["px_1000_vwap"].shift(-2).fillna((o2 + c2) / 2.0)

        lp1, ld1 = _lu(pc1.to_numpy(float)), _ld(pc1.to_numpy(float))
        lp2, ld2 = _lu(pc2.to_numpy(float)), _ld(pc2.to_numpy(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            ex1 = ((o1 / pc1 - 1).abs() > 0.12) | ((c1 / pc1 - 1).abs() > 0.12)
            ex2 = ((o2 / pc2 - 1).abs() > 0.12) | ((c2 / pc2 - 1).abs() > 0.12)
            ex3 = (o3 / pc3 - 1).abs() > 0.12
            ok = (d1.notna() & d2.notna() & ((d1 - d["date"]).dt.days <= 10) &
                  ((d2 - d["date"]).dt.days <= 15) & (~ex1) & (~ex2) & (o1 > 0) & (o2 > 0))
            t2_dt_locked = h2.to_numpy(float) <= ld2 + TOL
            has_t3 = d3.notna() & (~ex3) & (o3 > 0) & ((d3 - d2).dt.days <= 10)
            zt_0935_2 = p0935_2.notna() & (p0935_2.to_numpy(float) >= lp2 - TOL)
            zt_c1 = c1.to_numpy(float) >= lp1 - TOL
            zt_c2 = c2.to_numpy(float) >= lp2 - TOL

            exit_rule2 = np.where(t2_dt_locked & has_t3, o3, np.where(zt_0935_2, c2, vw10_2))
            hold_to_c2 = zt_c1 | zt_0935_2
            hold_to_t3 = (t2_dt_locked & has_t3) | (hold_to_c2 & zt_c2 & has_t3)
            exit_causal_trail = np.where(
                t2_dt_locked & has_t3, o3,
                np.where(hold_to_c2, np.where(zt_c2 & has_t3, o3, c2), vw10_2),
            )
            exit_date_trail = np.where(hold_to_t3, d3, d2)

        sub = pd.DataFrame({
            "代码": code, "上榜日": d["date"], "ok": ok.astype(int), "hist_st": st_t0_or_t1.astype(int),
            "buy_date": d1, "exit_date_r2": np.where(t2_dt_locked & has_t3, d3, d2),
            "exit_date_trail": exit_date_trail,
            "pc1": pc1, "o1": o1, "c1": c1, "p0930_1": p0930_1, "p0935_1": p0935_1,
            "lp1": lp1, "ld1": ld1,
            "exit_rule2": exit_rule2, "exit_causal_trail": exit_causal_trail,
        })
        parts.append(sub[sub["ok"] == 1].drop(columns=["ok"]))

    n0 = len(df)
    df = df.merge(pd.concat(parts, ignore_index=True), on=["代码", "上榜日"], how="inner")
    is_st = (df["st_reason"] == 1) | (df["hist_st"] == 1)
    log.append(f"样本基准：原始 {n0:,} -> 对齐执行价 {len(df):,} -> 剔除隐性 ST {int(is_st.sum()):,} -> 纯净主板 {int((~is_st).sum()):,} 行")
    df = df[~is_st].reset_index(drop=True)
    df["buy_date"] = pd.to_datetime(df["buy_date"])
    df["exit_date_r2"] = pd.to_datetime(df["exit_date_r2"])
    df["exit_date_trail"] = pd.to_datetime(df["exit_date_trail"])

    # 可买掩码（严禁一字涨跌停）
    df["filled_le3"] = (df["o1"] <= df["pc1"] * 1.03 + 1e-6) & (df["o1"] < df["lp1"] - TOL) & (df["o1"] > df["ld1"] + TOL) & df["p0930_1"].notna()
    df["t1_gap"] = (df["o1"] / df["pc1"] - 1.0) * 100.0

    # 成本后净收益（同时计算 09:25 o1 / 09:30 首笔开盘 / 09:35 收盘压力测试）
    for tag, bcol in [("o1", "o1"), ("p30", "p0930_1"), ("p35", "p0935_1")]:
        df[f"net_{tag}_r2"] = ((df["exit_rule2"] / df[bcol]) * (1.0 - COST) - 1.0) * 100.0
        df[f"net_{tag}_trail"] = ((df["exit_causal_trail"] / df[bcol]) * (1.0 - COST) - 1.0) * 100.0

    # 09:25 龙虎榜池实时竞价情绪（全部 09:25:05 已知，无任何未来）
    grp = ["上榜日", "buy_date"]
    df["t1_lhb_gap_mean"] = df.groupby(grp)["t1_gap"].transform("mean")
    df["t1_lhb_gap_med"] = df.groupby(grp)["t1_gap"].transform("median")
    df["t1_lhb_rel_gap"] = df["t1_gap"] - df["t1_lhb_gap_mean"]
    df["t1_lhb_gap_rank"] = df.groupby(grp)["t1_gap"].rank(pct=True)
    df["t1_lhb_zt_open_ratio"] = (df["o1"] >= df["lp1"] - TOL).groupby([df["上榜日"], df["buy_date"]]).transform("mean")
    df["t1_lhb_dt_open_ratio"] = (df["o1"] <= df["ld1"] + TOL).groupby([df["上榜日"], df["buy_date"]]).transform("mean")
    df["t1_lhb_neg_ratio"] = (df["t1_gap"] < 0).groupby([df["上榜日"], df["buy_date"]]).transform("mean")
    # 个股 T+1 竞价跳空 vs T 日涨幅的背离（强转弱 vs 弱转强 / 过度低开）
    df["t1_gap_vs_t_ret"] = df["t1_gap"] - df["f_pct_chg"] * 100.0
    df["t1_gap_vs_mkt_all"] = df["t1_gap"] - df["t1_mkt_all_gap_mean"]
    df["t1_gap_vs_peer"] = df["t1_gap"] - df["t1_peer_gap_mean"]

    t1_lhb_auc = [
        "t1_gap", "t1_lhb_gap_mean", "t1_lhb_gap_med", "t1_lhb_rel_gap", "t1_lhb_gap_rank",
        "t1_lhb_zt_open_ratio", "t1_lhb_dt_open_ratio", "t1_lhb_neg_ratio",
        "t1_gap_vs_t_ret", "t1_gap_vs_mkt_all", "t1_gap_vs_peer",
    ]
    t1_auc_all = t1_lhb_auc + T1_SECTOR_AUCTION_FEATURES  # 18 维 09:25 实时竞价特征

    # 日内截面百分位（纯当日截面，零未来）
    xs_src = [
        "f_net_buy_ratio", "f_lhb_share", "f_turnover", "f_pct_chg", "p_ret_5", "p_ret_20",
        "p_atr14_pct", "p_vol_ratio", "m_close_vwap_dev", "m_tail30_ret", "m_rebound_from_low",
        "st_lhasa_buy_ratio", "st_buyer_ewm_o1o2", "st_strong_synergy",
        "sec_excess_ret", "sec_zt_cnt", "peer_corr_ret", "peer_corr_excess",
    ]
    xs_cols = []
    for c in xs_src:
        nc = f"xs_{c}"
        df[nc] = df.groupby("上榜日")[c].rank(pct=True)
        xs_cols.append(nc)

    # 特征分组
    old_109 = base_feats + INTRADAY_FEATURES + OLD_REGIME_COLS + OLD_SEAT_COLS
    all_t_new = base_feats + INTRADAY_FEATURES + REGIME_MKT_FEATURES + SEAT_FEATURES + SECTOR_FEATURES  # 138维

    mkt_t_cols = MARKET_REGIME_COLS + [
        "f_peer_n", "f_core_n", "f_mkt_net_sum_yi", "f_mkt_net_pos_ratio",
        "f_mkt_heat", "f_mkt_n_core_chg", "f_mkt_net_sum_chg",
    ]
    mkt_auc_cols = mkt_t_cols + [
        "t1_lhb_gap_mean", "t1_lhb_gap_med", "t1_lhb_zt_open_ratio",
        "t1_lhb_dt_open_ratio", "t1_lhb_neg_ratio",
        "t1_mkt_all_gap_mean", "t1_mkt_all_zt_open", "t1_mkt_all_dt_open",
    ]
    stock_t_cols = [c for c in all_t_new if c not in mkt_t_cols] + xs_cols
    stock_auc_cols = stock_t_cols + [
        "t1_gap", "t1_lhb_rel_gap", "t1_lhb_gap_rank", "t1_gap_vs_t_ret",
        "t1_gap_vs_mkt_all", "t1_gap_vs_peer",
        "t1_sec_gap_mean", "t1_sec_zt_open_cnt", "t1_sec_rel_gap", "t1_peer_gap_mean",
    ]

    fsets = {
        "F0_Base66": base_feats,
        "F1_Stage2_109": old_109,
        "F2_+Trend7": old_109 + NEW_TREND_COLS,
        "F3_+SeatDecay7": old_109 + SEAT_DECAY_FEATURES,
        "F4_+Sector15": old_109 + SECTOR_FEATURES,
        "F5_AllT_138": all_t_new,
        "F6_AllT_138+XS": all_t_new + xs_cols,
        "F7_Auc0925_All": all_t_new + xs_cols + t1_auc_all,
        "mkt_t_cols": mkt_t_cols,
        "mkt_auc_cols": mkt_auc_cols,
        "stock_t_cols": stock_t_cols,
        "stock_auc_cols": stock_auc_cols,
    }
    return df, fsets


def run_ablation(df: pd.DataFrame, fsets: dict[str, list[str]], log: list[str]) -> dict:
    log.append("\n=== Part A: 新增特征块严格滚动消融（纯净非 ST 主板，2023-2026 四折，filled_le3 可买池）===")
    d = df[df["filled_le3"] & df["net_p30_trail"].notna()].copy()
    d["y_win1"] = (d["net_p30_trail"] > 1.0).astype(float)
    dates_all = np.sort(d["上榜日"].unique())

    res = {}
    base_auc = None
    keys = ["F0_Base66", "F1_Stage2_109", "F2_+Trend7", "F3_+SeatDecay7",
            "F4_+Sector15", "F5_AllT_138", "F6_AllT_138+XS", "F7_Auc0925_All"]
    for name in keys:
        cols = fsets[name]
        f_aucs, f_ics = [], []
        for tr_end, te_s, te_e in ANNUAL_FOLDS:
            cutoff = dates_all[dates_all <= np.datetime64(tr_end)][-EMBARGO]
            tr = d[d["上榜日"] <= cutoff]
            te = d[(d["上榜日"] >= np.datetime64(te_s)) & (d["上榜日"] <= np.datetime64(te_e))]
            w = _decay_weights(tr["上榜日"], cutoff)
            m = lgb.train(PARAMS_LGB_CLS, lgb.Dataset(tr[cols], label=tr["y_win1"], weight=w), num_boost_round=400)
            pred = m.predict(te[cols])
            f_aucs.append(round(float(roc_auc_score(te["y_win1"], pred)), 4))
            # 日内截面 RankIC
            tmp = pd.DataFrame({"dt": te["上榜日"].to_numpy(), "p": pred, "r": te["net_p30_trail"].to_numpy()})
            ics = [g["p"].corr(g["r"], method="spearman") for _, g in tmp.groupby("dt") if len(g) >= 5 and g["p"].nunique() > 1]
            f_ics.append(round(float(np.nanmean(ics)), 4))
        mu = round(float(np.mean(f_aucs)), 4)
        mu_ic = round(float(np.mean(f_ics)), 4)
        if base_auc is None:
            base_auc = mu
        res[name] = {"n_feats": len(cols), "mean_auc": mu, "delta": round(mu - base_auc, 4),
                     "folds": f_aucs, "within_day_ic": mu_ic}
        log.append(f"  {name:<16s} ({len(cols):>3d}维) | 均AUC {mu:.4f} ({mu-base_auc:+.4f}) | 日内RankIC {mu_ic:+.4f} | 23-26: {f_aucs}")
    return res


def _fit_linear_reg(X: pd.DataFrame, y: np.ndarray, w: np.ndarray, alpha: float = 500.0) -> Pipeline:
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", RobustScaler(quantile_range=(5.0, 95.0))),
        ("reg", Ridge(alpha=alpha)),
    ])
    pipe.fit(X.to_numpy(dtype=float), y, reg__sample_weight=w)
    return pipe


def _fit_linear_cls(X: pd.DataFrame, y: np.ndarray, w: np.ndarray, C: float = 0.03) -> Pipeline:
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", RobustScaler(quantile_range=(5.0, 95.0))),
        ("clf", LogisticRegression(C=C, max_iter=300, solver="lbfgs")),
    ])
    pipe.fit(X.to_numpy(dtype=float), y, clf__sample_weight=w)
    return pipe


def _zscore_by_day(s: pd.Series, dates: pd.Series) -> pd.Series:
    g = s.groupby(dates)
    mu = g.transform("mean")
    sd = g.transform("std").replace(0, np.nan)
    return ((s - mu) / sd).fillna(0.0).clip(-3.5, 3.5)


def run_quarterly_models(df: pd.DataFrame, fsets: dict[str, list[str]], log: list[str]) -> pd.DataFrame:
    """运行 2022Q1~2026Q4 季度滚动训练（同时保留 2023-2026 年度旧 S1c 基线对照）。"""
    log.append("\n=== Part B: 季度滚动 + 时间衰减 + 异质集成 + 择时选股解耦 训练 ===")
    t0 = time.time()

    d_sub = df[df["filled_le3"] & df["net_p30_trail"].notna()].copy()
    dates_all = np.sort(d_sub["上榜日"].unique())

    # 1) 旧版 S1c 年度基线（109 特征、年度滚动、350 轮无衰减、Exit_Rule2）
    old_109 = fsets["F1_Stage2_109"]
    base_preds = {}
    for tr_end, te_s, te_e in ANNUAL_FOLDS:
        cutoff = dates_all[dates_all <= np.datetime64(tr_end)][-EMBARGO]
        tr = d_sub[d_sub["上榜日"] <= cutoff]
        te = d_sub[(d_sub["上榜日"] >= np.datetime64(te_s)) & (d_sub["上榜日"] <= np.datetime64(te_e))]
        m = lgb.train(PARAMS_OLD_28, lgb.Dataset(tr[old_109], label=(tr["net_o1_r2"] > 1.0).astype(float)), num_boost_round=350)
        for idx, val in zip(te.index, m.predict(te[old_109])):
            base_preds[idx] = float(val)
    d_sub["p_old_s1c"] = d_sub.index.map(base_preds)

    # 日级聚合表（专供市场择时模型 M_timing 训练：1 行 = 1 交易日）
    mkt_auc_cols = fsets["mkt_auc_cols"]
    day_tbl = d_sub.groupby("上榜日", as_index=False).agg(
        day_n=("net_p30_trail", "size"),
        day_mean_ret=("net_p30_trail", "mean"),
        day_win_rate=("net_p30_trail", lambda s: float((s > 0).mean())),
        **{c: (c, "first") for c in mkt_auc_cols},
    ).sort_values("上榜日").reset_index(drop=True)

    f_joint = fsets["F7_Auc0925_All"]
    f_stock = fsets["stock_auc_cols"]
    f_t_all = fsets["F6_AllT_138+XS"]

    oos_parts = []
    for qi, (tr_end, te_s, te_e) in enumerate(QUARTERLY_FOLDS):
        before = dates_all[dates_all <= np.datetime64(tr_end)]
        if len(before) <= EMBARGO:
            continue
        cutoff = before[-EMBARGO]
        tr = d_sub[d_sub["上榜日"] <= cutoff].copy()
        te = d_sub[(d_sub["上榜日"] >= np.datetime64(te_s)) & (d_sub["上榜日"] <= np.datetime64(te_e))].copy()
        if len(tr) < 1500 or len(te) < 10:
            continue

        w = _decay_weights(tr["上榜日"], cutoff, HALF_LIFE_DAYS)
        y_bin1 = (tr["net_p30_trail"] > 1.0).astype(float).to_numpy()
        y_cont = tr["net_p30_trail"].clip(-12.0, 18.0).to_numpy(float)

        # --- Arm 0: 纯 T 日全维升级（138+XS，用于对照 09:25 竞价的真实增量）---
        m_t_cls = lgb.train(PARAMS_LGB_CLS, lgb.Dataset(tr[f_t_all], label=y_bin1, weight=w), num_boost_round=400)
        te["p_t_only"] = m_t_cls.predict(te[f_t_all])

        # --- Arm 1: 09:25 全维异质集成 M_joint（LGB-Cls + HGB-Cls + LogReg + LGB-Huber）---
        m_j_lgb = lgb.train(PARAMS_LGB_CLS, lgb.Dataset(tr[f_joint], label=y_bin1, weight=w), num_boost_round=400)
        m_j_hgb = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.03, max_depth=4, min_samples_leaf=100,
            l2_regularization=15.0, random_state=42 + qi,
        )
        m_j_hgb.fit(tr[f_joint].to_numpy(dtype=float), y_bin1.astype(int), sample_weight=w)
        m_j_lr = _fit_linear_cls(tr[f_joint], y_bin1.astype(int), w, C=0.02)
        m_j_hub = lgb.train(PARAMS_LGB_REG, lgb.Dataset(tr[f_joint], label=y_cont, weight=w), num_boost_round=400)

        te["p_j_lgb"] = m_j_lgb.predict(te[f_joint])
        te["p_j_hgb"] = m_j_hgb.predict_proba(te[f_joint].to_numpy(dtype=float))[:, 1]
        te["p_j_lr"] = m_j_lr.predict_proba(te[f_joint].to_numpy(dtype=float))[:, 1]
        te["r_j_hub"] = m_j_hub.predict(te[f_joint])
        # 概率异质融合（三类不同模型族：LightGBM + HistGB + 正则逻辑回归）
        te["p_joint_ens"] = 0.50 * te["p_j_lgb"] + 0.30 * te["p_j_hgb"] + 0.20 * te["p_j_lr"]

        # --- Arm 2: 日级市场择时模型 M_timing（1 行 = 1 交易日，LGBM + Ridge 集成）---
        d_tr = day_tbl[day_tbl["上榜日"] <= cutoff].copy()
        d_te = day_tbl[(day_tbl["上榜日"] >= np.datetime64(te_s)) & (day_tbl["上榜日"] <= np.datetime64(te_e))].copy()
        w_day = _decay_weights(d_tr["上榜日"], cutoff, HALF_LIFE_DAYS)
        y_day_good = (d_tr["day_mean_ret"] > 0.0).astype(float).to_numpy()
        y_day_ret = d_tr["day_mean_ret"].clip(-6.0, 6.0).to_numpy(float)

        mt_lgb = lgb.train(PARAMS_LGB_TIMING, lgb.Dataset(d_tr[mkt_auc_cols], label=y_day_good, weight=w_day), num_boost_round=180)
        mt_lr = _fit_linear_cls(d_tr[mkt_auc_cols], y_day_good.astype(int), w_day, C=0.05)
        mt_rdg = _fit_linear_reg(d_tr[mkt_auc_cols], y_day_ret, w_day, alpha=150.0)

        d_te["p_mkt_lgb"] = mt_lgb.predict(d_te[mkt_auc_cols])
        d_te["p_mkt_lr"] = mt_lr.predict_proba(d_te[mkt_auc_cols].to_numpy(dtype=float))[:, 1]
        d_te["r_mkt_rdg"] = mt_rdg.predict(d_te[mkt_auc_cols].to_numpy(dtype=float))
        d_te["p_timing"] = 0.50 * d_te["p_mkt_lgb"] + 0.50 * d_te["p_mkt_lr"]
        te = te.merge(d_te[["上榜日", "p_timing", "r_mkt_rdg"]], on="上榜日", how="left")

        # --- Arm 3: 纯截面个股排序模型 M_stock（去均值超额目标，四模型异质集成）---
        tr["day_mean"] = tr.groupby("上榜日")["net_p30_trail"].transform("mean")
        tr["y_excess"] = (tr["net_p30_trail"] - tr["day_mean"]).clip(-12.0, 15.0)
        y_ex = tr["y_excess"].to_numpy(float)
        y_ex_bin = (tr["y_excess"] > 0.5).astype(float).to_numpy()

        # 3a) LGB-Huber on y_excess
        ms_hub = lgb.train(PARAMS_LGB_REG, lgb.Dataset(tr[f_stock], label=y_ex, weight=w), num_boost_round=350)
        # 3b) LGB-LambdaRank on 5-grade excess relevance (0..4)
        tr_q, grp_q = build_query(tr)
        w_q = _decay_weights(tr_q["上榜日"], cutoff, HALF_LIFE_DAYS)
        ex_q = tr_q["y_excess"].to_numpy(float)
        rel_q = np.select([ex_q >= 6.0, ex_q >= 2.5, ex_q >= 0.5, ex_q >= -2.0], [4, 3, 2, 1], 0).astype(np.int32)
        ms_rk = lgb.train(PARAMS_LGB_RANK, lgb.Dataset(tr_q[f_stock], label=rel_q, group=grp_q, weight=w_q), num_boost_round=350)
        # 3c) HistGradientBoostingRegressor (MAE loss)
        ms_hgb = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.03, max_depth=4,
            min_samples_leaf=100, l2_regularization=15.0, random_state=100 + qi,
        )
        ms_hgb.fit(tr[f_stock].to_numpy(dtype=float), y_ex, sample_weight=w)
        # 3d) Ridge on stock features
        ms_rdg = _fit_linear_reg(tr[f_stock], y_ex, w, alpha=800.0)
        # 3e) LGB-Cls on y_excess > 0.5
        ms_cls = lgb.train(PARAMS_LGB_CLS, lgb.Dataset(tr[f_stock], label=y_ex_bin, weight=w), num_boost_round=350)

        te["s_stk_hub"] = ms_hub.predict(te[f_stock])
        te["s_stk_rk"] = ms_rk.predict(te[f_stock])
        te["s_stk_hgb"] = ms_hgb.predict(te[f_stock].to_numpy(dtype=float))
        te["s_stk_rdg"] = ms_rdg.predict(te[f_stock].to_numpy(dtype=float))
        te["s_stk_cls"] = ms_cls.predict(te[f_stock])

        # 日内标准化融合（避免量纲差异，且纯由当日截面决定，零未来）
        te["s_stock_ens"] = (
            0.30 * _zscore_by_day(te["s_stk_rk"], te["上榜日"]) +
            0.25 * _zscore_by_day(te["s_stk_hub"], te["上榜日"]) +
            0.20 * _zscore_by_day(te["s_stk_cls"], te["上榜日"]) +
            0.15 * _zscore_by_day(te["s_stk_hgb"], te["上榜日"]) +
            0.10 * _zscore_by_day(te["s_stk_rdg"], te["上榜日"])
        )
        te["quarter"] = f"{te_s[:4]}Q{(int(te_s[5:7]) - 1) // 3 + 1}"
        oos_parts.append(te)

    oos = pd.concat(oos_parts, ignore_index=True).sort_values(["上榜日", "代码"]).reset_index(drop=True)
    log.append(f"  20 折季度滚动（2022Q1-2026Q4）完成：{len(oos):,} 行样本外预测 | 耗时 {time.time() - t0:.1f}s")
    return oos


def add_rolling_calibration(oos: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    """严格因果按季滚动校准：每季度只用 < 当季起点 最近 360 交易日的 OOS 预测拟合 Isotonic 与经验分位。"""
    d = oos.copy()
    d["y_win1"] = (d["net_p30_trail"] > 1.0).astype(float)
    d["y_win0"] = (d["net_p30_trail"] > 0.0).astype(float)

    # 合成解耦综合分（择时概率 + 截面选股加权）与终极融合分（联合异质集成 + 解耦双层融合）
    # 均只用已算出的模型输出，绝对刻度交由下方严格滚动校准映射到历史概率/分位！
    d["s_decoupled"] = 0.65 * ((d["p_timing"] - 0.45) / 0.12) + 0.35 * d["s_stock_ens"]
    d["s_master"] = (
        0.55 * ((d["p_joint_ens"] - 0.36) / 0.08) +
        0.25 * ((d["p_timing"] - 0.45) / 0.12) +
        0.20 * d["s_stock_ens"]
    )
    # 排序专用分：兼顾期望收益(Huber) + 纯截面排位(s_stock_ens) + 胜率概率(p_joint_ens)
    d["rank_score"] = (
        0.40 * _zscore_by_day(d["p_joint_ens"], d["上榜日"]) +
        0.35 * d["s_stock_ens"] +
        0.25 * _zscore_by_day(d["r_j_hub"], d["上榜日"])
    )

    score_cols = ["p_t_only", "p_j_lgb", "p_joint_ens", "s_decoupled", "s_master", "p_timing"]
    for sc in score_cols:
        d[f"{sc}_cal"] = np.nan
        d[f"{sc}_qroll"] = np.nan

    quarters = sorted(d["quarter"].unique())
    for q in quarters:
        cur_mask = d["quarter"] == q
        q_start = d.loc[cur_mask, "上榜日"].min()
        # 严格只取在当季首日前已完全卖出结算的历史 OOS 窗口（过去 240~360 交易日）
        hist_all = d[(d["上榜日"] < q_start) & (d["exit_date_trail"] < q_start)]
        if len(hist_all) < 1000:
            continue
        hist_days = np.sort(hist_all["上榜日"].unique())[-360:]
        hist = hist_all[hist_all["上榜日"].isin(hist_days)]

        for sc in score_cols:
            h_s = hist[sc].to_numpy(float)
            h_y = hist["y_win1"].to_numpy(float)
            ok = np.isfinite(h_s) & np.isfinite(h_y)
            if ok.sum() < 500:
                continue
            # 1) Isotonic 概率校准（单调保序）
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            ir.fit(h_s[ok], h_y[ok])
            cur_s = d.loc[cur_mask, sc].to_numpy(float)
            d.loc[cur_mask, f"{sc}_cal"] = ir.predict(np.nan_to_num(cur_s, nan=float(np.nanmedian(h_s[ok]))))
            # 2) 严格滚动经验分位（ECDF，彻底消除跨年分布漂移！）
            sorted_h = np.sort(h_s[ok])
            q_vals = np.searchsorted(sorted_h, cur_s, side="right") / float(len(sorted_h))
            d.loc[cur_mask, f"{sc}_qroll"] = q_vals

    # 检查 2023-2026 OOS 诊断指标
    ev = d[d["上榜日"] >= "2023-01-01"].copy()
    log.append("\n--- 2023-2026 四年正式评估期（16 季滚动，n={:,}）核心模型诊断 ---".format(len(ev)))
    for col, desc in [
        ("p_old_s1c", "旧基线 S1c (109维, 年度, 单LGB)"),
        ("p_t_only", "新版纯T日 (138+XS, 季度+衰减)"),
        ("p_j_lgb", "09:25 单LGB (156+XS, 季度+衰减)"),
        ("p_joint_ens", "09:25 异质集成 (LGB+HGB+LR)"),
        ("p_timing", "解耦-纯日级择时 (LGB+LR)"),
        ("s_stock_ens", "解耦-纯截面选股 (Rank+Huber+Cls+HGB+Ridge)"),
        ("s_decoupled", "解耦双层合成 (Timing + Stock)"),
        ("s_master", "终极双轨融合 (Joint + Timing + Stock)"),
    ]:
        sub = ev.dropna(subset=[col, "y_win1"])
        g_auc = roc_auc_score(sub["y_win1"], sub[col])
        f_aucs = [round(float(roc_auc_score(sub.loc[sub["上榜日"].dt.year == y, "y_win1"],
                                            sub.loc[sub["上榜日"].dt.year == y, col])), 4) for y in (2023, 2024, 2025, 2026)]
        # 日内截面 RankIC & 日级择时 RankIC
        w_ics = [g[col].corr(g["net_p30_trail"], method="spearman") for _, g in sub.groupby("上榜日") if len(g) >= 5 and g[col].nunique() > 1]
        day_agg = sub.groupby("上榜日").agg(sm=(col, "mean"), rm=("net_p30_trail", "mean"))
        d_ic = float(day_agg["sm"].corr(day_agg["rm"], method="spearman"))
        log.append(f"  {desc:<44s} | 均AUC {g_auc:.4f} {f_aucs} | 日内IC {np.nanmean(w_ics):+.4f} | 择时IC {d_ic:+.4f}")

    return d


def portfolio_sim(
    picks: pd.DataFrame,
    rcol: str,
    exit_date_col: str,
    max_slots: int = 4,
    slot_weight: float = 0.25,
    extra_cost_pct: float = 0.0,
) -> dict:
    """真实资金槽位占资组合回测（严格按 buy_date 买入占用 1 个槽位，至 exit_date 收盘释放）。"""
    if picks.empty:
        return {"n": 0}
    p = picks.dropna(subset=[rcol, "buy_date", exit_date_col]).sort_values(["buy_date", "上榜日"]).copy()
    if p.empty:
        return {"n": 0}

    # 按交易日推进：每日先释放 exit_date <= today 的已平仓收益，再按剩余槽位执行当日新信号
    all_days = sorted(set(p["buy_date"].unique()) | set(p[exit_date_col].unique()))
    by_buy = {dt: grp for dt, grp in p.groupby("buy_date", sort=True)}

    equity = 1.0
    active: list[tuple[pd.Timestamp, float, float]] = []  # (exit_date, capital_alloc, net_ret_frac)
    executed_rows = []
    eq_curve = []

    for dt in all_days:
        # 1) 买前：严格释放 exit_date < dt 的头寸（exit_date == dt 时盘中/收盘卖出，资金 T+2 收盘后才回流，故早盘买点不可复用当天卖出资金！）
        still = []
        for ex_d, alloc, ret_f in active:
            if ex_d < dt:
                equity += alloc * ret_f
            else:
                still.append((ex_d, alloc, ret_f))
        active = still

        # 2) 按空余槽位买入当日信号
        free_slots = max_slots - len(active)
        day_cands = by_buy.get(dt)
        if day_cands is not None and free_slots > 0:
            take = day_cands.iloc[:free_slots]
            for _, row in take.iterrows():
                alloc = equity * slot_weight
                ret_f = (float(row[rcol]) - extra_cost_pct) / 100.0
                active.append((row[exit_date_col], alloc, ret_f))
                executed_rows.append((row["上榜日"], float(row[rcol]) - extra_cost_pct))

        # 3) 收盘结算 exit_date == dt 的头寸
        still2 = []
        for ex_d, alloc, ret_f in active:
            if ex_d <= dt:
                equity += alloc * ret_f
            else:
                still2.append((ex_d, alloc, ret_f))
        active = still2
        eq_curve.append((dt, equity))

    # 结清末尾残余仓位
    for _, alloc, ret_f in active:
        equity += alloc * ret_f
    if eq_curve:
        eq_curve[-1] = (eq_curve[-1][0], equity)

    edf = pd.DataFrame(eq_curve, columns=["date", "eq"]).set_index("date")
    # 映射到完整交易日历算年化夏普与最大回撤
    full_idx = pd.bdate_range(edf.index.min(), edf.index.max())
    eq_s = edf["eq"].reindex(full_idx).ffill().fillna(1.0)
    daily_r = eq_s.pct_change().dropna()
    n_years = max((edf.index.max() - edf.index.min()).days / 365.25, 0.25)
    cagr = (equity ** (1.0 / n_years) - 1.0) * 100.0
    mdd = float((eq_s / eq_s.cummax() - 1.0).min() * 100.0)
    sharpe = float(daily_r.mean() / daily_r.std() * np.sqrt(252)) if daily_r.std() > 1e-12 else 0.0
    calmar = cagr / abs(mdd) if mdd < -1e-6 else np.nan

    ex_df = pd.DataFrame(executed_rows, columns=["上榜日", "ret"])
    r = ex_df["ret"].to_numpy(float)
    tstat = float(r.mean() / (r.std() / np.sqrt(len(r)))) if len(r) > 1 and r.std() > 0 else 0.0
    by_yr = {}
    for y in (2023, 2024, 2025, 2026):
        sy = ex_df.loc[ex_df["上榜日"].dt.year == y, "ret"]
        by_yr[str(y)] = {
            "n": int(len(sy)),
            "mean": round(float(sy.mean()), 2) if len(sy) else None,
            "win": round(float((sy > 0).mean() * 100.0), 1) if len(sy) else None,
        }

    return {
        "n": int(len(r)),
        "days": int(ex_df["上榜日"].nunique()),
        "mean": round(float(r.mean()), 2),
        "med": round(float(np.median(r)), 2),
        "win": round(float((r > 0).mean() * 100.0), 1),
        "tstat": round(tstat, 2),
        "cagr": round(float(cagr), 1),
        "mdd": round(float(mdd), 1),
        "sharpe": round(float(sharpe), 2),
        "calmar": round(float(calmar), 2) if np.isfinite(calmar) else None,
        "final_eq": round(float(equity), 3),
        "by_year": by_yr,
    }


def run_strategy_suite(oos: pd.DataFrame, log: list[str]) -> list[dict]:
    log.append("\n\n=== Part C: 真实资金槽位组合赛马（2023-2026 四年严格 OOS，单票 25% 仓位 / 上限 4 槽，扣 30bp 成本）===")
    ev = oos[oos["上榜日"] >= "2023-01-01"].copy()
    # 剔除「T日普通收跌(非跌停)」拖油瓶掩码
    no_weak_red = ~((ev["f_pct_chg"] < 0) & (ev["f_pct_chg"] > -0.095) & (ev["p_broke_limit"] == 0))

    results = []

    def eval_cfg(
        name: str,
        sub: pd.DataFrame,
        rank_col: str,
        rcol: str = "net_p30_trail",
        ex_date: str = "exit_date_trail",
        k: int = 2,
        extra_cost: float = 0.0,
    ) -> pd.DataFrame:
        picks = sub.sort_values(["上榜日", rank_col], ascending=[True, False]).groupby("上榜日").head(k)
        st = portfolio_sim(picks, rcol, ex_date, max_slots=4, slot_weight=0.25, extra_cost_pct=extra_cost)
        st["name"] = name
        results.append(st)
        if st["n"] == 0:
            log.append(f"  {name:<52s} | 0 笔")
            return picks
        yrs = " ".join(
            f"{y[2:]}:{st['by_year'][y]['mean']:+5.2f}({st['by_year'][y]['n']:>2d},{st['by_year'][y]['win']:>4.0f}%)"
            if st["by_year"][y]["n"] else f"{y[2:]}:0"
            for y in ("2023", "2024", "2025", "2026")
        )
        log.append(
            f"  {name:<52s} | n={st['n']:>3d}({st['days']:>3d}d) | 均{st['mean']:+5.2f}% 中{st['med']:+5.2f}% "
            f"| 胜{st['win']:4.1f}% t={st['tstat']:4.2f} | 年化{st['cagr']:+5.1f}% 撤{st['mdd']:5.1f}% 夏普{st['sharpe']:4.2f} | {yrs}"
        )
        return picks

    # 0. 旧阶段二 S1c 基线（同口径 25% 仓位 4 槽）
    eval_cfg("0. 旧基线 S1c (109维年度单LGB, ≤+3%, Rule2)",
             ev[ev["p_old_s1c"] >= 0.52], "p_old_s1c", "net_o1_r2", "exit_date_r2", k=2)
    eval_cfg("0b. 旧基线 S1c 仅加 gap≤-2% + causal_trail",
             ev[(ev["p_old_s1c"] >= 0.52) & (ev["t1_gap"] <= -2.0)], "p_old_s1c", "net_o1_trail", "exit_date_trail", k=2)

    # 1. 纯 T 日新特征 + 季度滚动校准（对照：不看 09:25 竞价）
    eval_cfg("1a. 纯T日(138+XS) 滚动分位Top5% (q≥0.95) causal_trail",
             ev[ev["p_t_only_qroll"] >= 0.95], "p_t_only", "net_o1_trail", "exit_date_trail", k=2)
    eval_cfg("1b. 纯T日(138+XS) q≥0.95 + gap≤-2% causal_trail",
             ev[(ev["p_t_only_qroll"] >= 0.95) & (ev["t1_gap"] <= -2.0)], "p_t_only", "net_o1_trail", "exit_date_trail", k=2)

    # 2. 09:25 竞价异质集成 + 严格滚动分位校准（消除跨年分布漂移！）
    eval_cfg("2a. 09:25异质集成 滚动Top5% (q≥0.95) -> trail",
             ev[ev["p_joint_ens_qroll"] >= 0.95], "rank_score", "net_p30_trail", "exit_date_trail", k=2)
    eval_cfg("2b. 09:25异质集成 滚动Top3% (q≥0.97) -> trail",
             ev[ev["p_joint_ens_qroll"] >= 0.97], "rank_score", "net_p30_trail", "exit_date_trail", k=2)
    eval_cfg("2c. 09:25异质集成 滚动Top2% (q≥0.98) -> trail",
             ev[ev["p_joint_ens_qroll"] >= 0.98], "rank_score", "net_p30_trail", "exit_date_trail", k=2)
    eval_cfg("2d. 09:25异质集成 校准概率 p_cal≥0.50 -> trail",
             ev[ev["p_joint_ens_cal"] >= 0.50], "rank_score", "net_p30_trail", "exit_date_trail", k=2)

    # 3. 择时与选股解耦双层（Timing 闸门 × Stock 排序）
    eval_cfg("3a. 纯解耦: Timing≥q70 & s_decoupled≥q95 -> trail",
             ev[(ev["p_timing_qroll"] >= 0.70) & (ev["s_decoupled_qroll"] >= 0.95)], "s_stock_ens", "net_p30_trail", "exit_date_trail", k=2)
    eval_cfg("3b. 纯解耦: Timing≥q75 & s_decoupled≥q97 -> trail",
             ev[(ev["p_timing_qroll"] >= 0.75) & (ev["s_decoupled_qroll"] >= 0.97)], "s_stock_ens", "net_p30_trail", "exit_date_trail", k=2)

    # 4. 终极双轨融合（Joint 异质集成 + 解耦 Timing×Stock + 滚动校准）
    p_m95 = eval_cfg("4a. 终极融合 s_master≥q95 (Top2, 09:30买) -> trail",
                     ev[ev["s_master_qroll"] >= 0.95], "rank_score", "net_p30_trail", "exit_date_trail", k=2)
    p_m97 = eval_cfg("4b. 终极融合 s_master≥q97 (Top2, 09:30买) -> trail",
                     ev[ev["s_master_qroll"] >= 0.97], "rank_score", "net_p30_trail", "exit_date_trail", k=2)
    eval_cfg("4c. 终极融合 s_master≥q98 (Top2, 09:30买) -> trail",
             ev[ev["s_master_qroll"] >= 0.98], "rank_score", "net_p30_trail", "exit_date_trail", k=2)
    eval_cfg("4d. 终极融合 s_master≥q95 + 剔T日普通跌 -> trail",
             ev[(ev["s_master_qroll"] >= 0.95) & no_weak_red], "rank_score", "net_p30_trail", "exit_date_trail", k=2)
    eval_cfg("4e. 终极融合 s_master≥q95 + gap≤-1% -> trail",
             ev[(ev["s_master_qroll"] >= 0.95) & (ev["t1_gap"] <= -1.0)], "rank_score", "net_p30_trail", "exit_date_trail", k=2)
    p_m95_m2 = eval_cfg("4f. 终极融合 s_master≥q95 + gap≤-2% -> trail",
                        ev[(ev["s_master_qroll"] >= 0.95) & (ev["t1_gap"] <= -2.0)], "rank_score", "net_p30_trail", "exit_date_trail", k=2)
    eval_cfg("4g. 终极融合 s_master≥q93 + gap≤-2% -> trail",
             ev[(ev["s_master_qroll"] >= 0.93) & (ev["t1_gap"] <= -2.0)], "rank_score", "net_p30_trail", "exit_date_trail", k=2)

    # 5. 严苛压力测试（双边 50bp 成本 + 拖到 09:35 收盘成交）
    log.append("\n--- 严苛压力测试（50bp 冲击成本 / 延迟至 09:35 收盘成交）---")
    eval_cfg("压测A1: 4a (s_master≥q95) @ 50bp 成本",
             ev[ev["s_master_qroll"] >= 0.95], "rank_score", "net_p30_trail", "exit_date_trail", k=2, extra_cost=0.20)
    eval_cfg("压测A2: 4a (s_master≥q95) @ 延迟09:35收盘买(30bp)",
             ev[ev["s_master_qroll"] >= 0.95], "rank_score", "net_p35_trail", "exit_date_trail", k=2)
    eval_cfg("压测B1: 4b (s_master≥q97) @ 50bp 成本",
             ev[ev["s_master_qroll"] >= 0.97], "rank_score", "net_p30_trail", "exit_date_trail", k=2, extra_cost=0.20)
    eval_cfg("压测B2: 4b (s_master≥q97) @ 延迟09:35收盘买(30bp)",
             ev[ev["s_master_qroll"] >= 0.97], "rank_score", "net_p35_trail", "exit_date_trail", k=2)
    eval_cfg("压测C1: 4f (s_master≥q95 & gap≤-2%) @ 50bp 成本",
             ev[(ev["s_master_qroll"] >= 0.95) & (ev["t1_gap"] <= -2.0)], "rank_score", "net_p30_trail", "exit_date_trail", k=2, extra_cost=0.20)
    eval_cfg("压测C2: 4f (s_master≥q95 & gap≤-2%) @ 延迟09:35买",
             ev[(ev["s_master_qroll"] >= 0.95) & (ev["t1_gap"] <= -2.0)], "rank_score", "net_p35_trail", "exit_date_trail", k=2)

    # 6. Top-K 单调性检查（验证解耦选股是否治好了旧 S1c "Top1 跑输 Top2" 的毛病！）
    log.append("\n--- 选股单调性检查（4a 触发日内 Rank #1 vs Rank #2 vs 池内均收益）---")
    act_days = set(p_m95["上榜日"])
    on_d = ev[ev["上榜日"].isin(act_days)].copy()
    on_d["rk_new"] = on_d.groupby("上榜日")["rank_score"].rank(ascending=False, method="first")
    for lbl, sub in [
        ("触发日全池均值（不选股）", on_d),
        ("触发日 s_master≥q95 全部", on_d[on_d["s_master_qroll"] >= 0.95]),
        ("触发日 Rank #1（按新 rank_score）", on_d[(on_d["s_master_qroll"] >= 0.95) & (on_d["rk_new"] == 1)]),
        ("触发日 Rank #2（按新 rank_score）", on_d[(on_d["s_master_qroll"] >= 0.95) & (on_d["rk_new"] == 2)]),
    ]:
        rr = sub["net_p30_trail"].dropna()
        log.append(f"  {lbl:<36s} | n={len(rr):>4d} | 均{rr.mean():+5.2f}% | 中{rr.median():+5.2f}% | 胜{(rr>0).mean()*100:4.1f}%")

    return results


def main() -> None:
    t0 = time.time()
    log: list[str] = ["=== Step 29: 深度策略与算法升级实验报告（零未来函数 + 真实资金槽位回测）==="]
    df, fsets = assemble_master(log)
    ablation = run_ablation(df, fsets, log)
    oos = run_quarterly_models(df, fsets, log)
    oos = add_rolling_calibration(oos, log)
    strats = run_strategy_suite(oos, log)

    # 保存精简 OOS 预测表供后续分析/可视化
    save_cols = [
        "代码", "名称", "上榜日", "buy_date", "exit_date_r2", "exit_date_trail",
        "quarter", "in_core_pool", "f_pct_chg", "p_is_zt", "p_broke_limit", "t1_gap",
        "net_o1_r2", "net_o1_trail", "net_p30_trail", "net_p35_trail",
        "p_old_s1c", "p_t_only", "p_t_only_qroll", "p_j_lgb", "p_joint_ens",
        "p_joint_ens_cal", "p_joint_ens_qroll", "p_timing", "p_timing_qroll",
        "s_stock_ens", "s_decoupled", "s_decoupled_qroll",
        "s_master", "s_master_cal", "s_master_qroll", "rank_score",
    ]
    oos[[c for c in save_cols if c in oos.columns]].to_parquet(OUT_OOS, index=False)

    log.append(f"\n总耗时：{time.time() - t0:.1f}s")
    text = "\n".join(log)
    print(text, flush=True)
    OUT_REPORT.write_text(text, encoding="utf-8")
    OUT_JSON.write_text(
        json.dumps({"ablation": ablation, "strategies": strats}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
