"""V2 冠军策略生产级推理、增量滚动追踪结算与 09:25 实时竞价重打分引擎（2 槽 × 25% 稳健半仓版）。

策略规格（经 Step 29 四年 16 季严格 OOS 验证）
    - 仓位约束：单票 25%，最多同时持有 2 槽（总仓位上限 50%）；警戒态自动减半至 12.5%，停用态 0% 禁买
    - 选股门槛：s_master >= 过去 180 交易日严格滚动 95% 分位（q180 >= 0.95）且 T+1 09:25 实际开盘 <= -2.0%（非一字跌停）
    - 排序方式：当日符合条件标的按 rank_score 降序取前 2 只（Top 2）
    - 执行窗口：09:25:05 自动重打分推送 -> 09:26–09:29 挂限价单（09:25开盘价 × 1.003）于 09:30 首拍成交
    - 因果出场（causal_trail）：T+1 收盘封板或 T+2 09:35 封板 -> 持有至 T+2 收盘（若 T+2 仍封板再延持至 T+3 开盘）；
                                其余于 T+2 09:30–10:00 分批均价卖出；T+2 一字跌停自动顺延 T+3 开盘
    - 增量滚动追踪：盘后由冻结 V2 模型自动对 lab29_oos_predictions.parquet 之后的新增交易日打分、
                    按严格因果 180 日滚动分位校准并按 causal_trail 结算真实收益，写入 v2_live_tracking.parquet，
                    既保持 lab29 基准表不可篡改，又让健康看板、净值曲线与休市回放实时滚动到最新已结算交易日。
    - 四层熔断：每次出信号前强制调用 src/models/health.py，任一层停用即硬锁 can_trade=False
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any
import json
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.features.build import available_features
from src.features.intraday import INTRADAY_FEATURES
from src.features.regime_mkt import MARKET_REGIME_COLS, REGIME_MKT_FEATURES, attach_regime_features
from src.features.seats import SEAT_FEATURES
from src.features.sector import SECTOR_FEATURES, T1_SECTOR_AUCTION_FEATURES
from src.labels.limit_price import TOL
from src.models.health import evaluate_model_health, render_health_report
from src.models.rank import build_query, seed_params

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
RAW_DAILY = ROOT / "data/raw/daily"
SECTOR_MAP = ROOT / "data/meta/stock_sector_map.parquet"
BUNDLE_PATH = PROC / "v2_deploy_bundle.joblib"
SIGNAL_PATH = PROC / "v2_latest_signal.json"
LAB29_OOS = PROC / "lab29_oos_predictions.parquet"
LIVE_TRACK_PATH = PROC / "v2_live_tracking.parquet"

# 2 槽 × 25% 稳健半仓配置（用户拍板定案）
MAX_SLOTS = 2
BASE_SLOT_PCT = 25.0
MAX_TOTAL_PCT = 50.0
GAP_CAP_PCT = -2.0
QROLL_THR = 0.95
QROLL_WINDOW_DAYS = 180
TOP_K = 2
LIMIT_CHASE_MULT = 1.003   # 09:26-09:29 挂单略高于 09:25 开盘价 0.3%，确保 09:30 首拍成交
EMBARGO = 10
HALF_LIFE_DAYS = 540.0
COST = 0.003

XS_SRC_COLS = [
    "f_net_buy_ratio", "f_lhb_share", "f_turnover", "f_pct_chg", "p_ret_5", "p_ret_20",
    "p_atr14_pct", "p_vol_ratio", "m_close_vwap_dev", "m_tail30_ret", "m_rebound_from_low",
    "st_lhasa_buy_ratio", "st_buyer_ewm_o1o2", "st_strong_synergy",
    "sec_excess_ret", "sec_zt_cnt", "peer_corr_ret", "peer_corr_excess",
]

T1_LHB_AUC_COLS = [
    "t1_gap", "t1_lhb_gap_mean", "t1_lhb_gap_med", "t1_lhb_rel_gap", "t1_lhb_gap_rank",
    "t1_lhb_zt_open_ratio", "t1_lhb_dt_open_ratio", "t1_lhb_neg_ratio",
    "t1_gap_vs_t_ret", "t1_gap_vs_mkt_all", "t1_gap_vs_peer",
]

TRACK_COLS = [
    "代码", "名称", "上榜日", "buy_date", "exit_date_trail", "quarter",
    "f_pct_chg", "t1_gap", "o1", "pc1", "net_p30_trail",
    "p_j_lgb", "p_joint_ens", "p_joint_ens_cal", "p_timing",
    "s_stock_ens", "s_master", "rank_score", "q180",
    "is_settled", "model_version", "model_cutoff",
]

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


def round_cent(val: float) -> float:
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _lu(pre: np.ndarray, r: float = 0.10) -> np.ndarray:
    return np.floor(pre * (1.0 + r) * 100.0 + 0.5 + 1e-8) / 100.0


def _ld(pre: np.ndarray, r: float = 0.10) -> np.ndarray:
    return np.floor(pre * (1.0 - r) * 100.0 + 0.5 + 1e-8) / 100.0


def _decay_weights(dates: pd.Series, cutoff: np.datetime64) -> np.ndarray:
    days_ago = np.maximum((cutoff - dates.to_numpy()).astype("timedelta64[D]").astype(float), 0.0)
    return np.exp(-np.log(2.0) * days_ago / HALF_LIFE_DAYS)


def _zscore_by_day(s: pd.Series, dates: pd.Series) -> pd.Series:
    g = s.groupby(dates)
    mu = g.transform("mean")
    sd = g.transform("std").replace(0, np.nan)
    return ((s - mu) / sd).fillna(0.0).clip(-3.5, 3.5)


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


def _build_feature_columns(base_feats: list[str]) -> dict[str, list[str]]:
    xs_cols = [f"xs_{c}" for c in XS_SRC_COLS]
    t1_auc_all = T1_LHB_AUC_COLS + T1_SECTOR_AUCTION_FEATURES
    all_t_new = base_feats + INTRADAY_FEATURES + REGIME_MKT_FEATURES + SEAT_FEATURES + SECTOR_FEATURES
    mkt_t_cols = MARKET_REGIME_COLS + [
        "f_peer_n", "f_core_n", "f_mkt_net_sum_yi", "f_mkt_net_pos_ratio",
        "f_mkt_heat", "f_mkt_n_core_chg", "f_mkt_net_sum_chg",
    ]
    mkt_auc_cols = mkt_t_cols + [
        "t1_lhb_gap_mean", "t1_lhb_gap_med", "t1_lhb_zt_open_ratio",
        "t1_lhb_dt_open_ratio", "t1_lhb_neg_ratio",
        "t1_mkt_all_gap_mean", "t1_mkt_all_zt_open", "t1_mkt_all_dt_open",
    ]
    stock_auc_cols = [c for c in all_t_new if c not in mkt_t_cols] + xs_cols + [
        "t1_gap", "t1_lhb_rel_gap", "t1_lhb_gap_rank", "t1_gap_vs_t_ret",
        "t1_gap_vs_mkt_all", "t1_gap_vs_peer",
        "t1_sec_gap_mean", "t1_sec_zt_open_cnt", "t1_sec_rel_gap", "t1_peer_gap_mean",
    ]
    return {
        "base_feats": base_feats,
        "xs_cols": xs_cols,
        "joint_cols": all_t_new + xs_cols + t1_auc_all,
        "mkt_auc_cols": mkt_auc_cols,
        "stock_auc_cols": stock_auc_cols,
    }


def _attach_all_t_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["代码"] = out["代码"].astype(str).str.zfill(6)
    out["上榜日"] = pd.to_datetime(out["上榜日"])

    for fn, cols in [
        ("intraday_features.parquet", INTRADAY_FEATURES),
        ("seat_features.parquet", SEAT_FEATURES),
        ("sector_features.parquet", SECTOR_FEATURES),
    ]:
        fp = PROC / fn
        if fp.exists():
            sub = pd.read_parquet(fp)
            sub["代码"] = sub["代码"].astype(str).str.zfill(6)
            sub["上榜日"] = pd.to_datetime(sub["上榜日"])
            drop_c = [c for c in cols if c in out.columns]
            if drop_c:
                out = out.drop(columns=drop_c)
            out = out.merge(sub[["代码", "上榜日"] + [c for c in cols if c in sub.columns]],
                            on=["代码", "上榜日"], how="left")
        else:
            for c in cols:
                if c not in out.columns:
                    out[c] = np.nan

    mkt_fp = PROC / "mkt_sentiment.parquet"
    if mkt_fp.exists():
        out = attach_regime_features(out, pd.read_parquet(mkt_fp))

    for c in XS_SRC_COLS:
        out[f"xs_{c}"] = out.groupby("上榜日")[c].rank(pct=True) if c in out.columns else np.nan
    return out


def _attach_t1_lhb_auction_features(df: pd.DataFrame) -> pd.DataFrame:
    """基于已知 T+1 09:25 开盘价构造龙虎榜截面竞价相对强弱特征（训练与增量打分共用）。"""
    out = df.copy()
    grp = ["上榜日", "buy_date"]
    out["t1_lhb_gap_mean"] = out.groupby(grp)["t1_gap"].transform("mean")
    out["t1_lhb_gap_med"] = out.groupby(grp)["t1_gap"].transform("median")
    out["t1_lhb_rel_gap"] = out["t1_gap"] - out["t1_lhb_gap_mean"]
    out["t1_lhb_gap_rank"] = out.groupby(grp)["t1_gap"].rank(pct=True)
    out["t1_lhb_zt_open_ratio"] = (out["o1"] >= out["lp1"] - TOL).groupby([out["上榜日"], out["buy_date"]]).transform("mean")
    out["t1_lhb_dt_open_ratio"] = (out["o1"] <= out["ld1"] + TOL).groupby([out["上榜日"], out["buy_date"]]).transform("mean")
    out["t1_lhb_neg_ratio"] = (out["t1_gap"] < 0).groupby([out["上榜日"], out["buy_date"]]).transform("mean")
    out["t1_gap_vs_t_ret"] = out["t1_gap"] - out["f_pct_chg"] * 100.0
    out["t1_gap_vs_mkt_all"] = out["t1_gap"] - out["t1_mkt_all_gap_mean"]
    out["t1_gap_vs_peer"] = out["t1_gap"] - out["t1_peer_gap_mean"]
    return out


def build_t1_and_causal_settlement(
    codes: list[str],
    raw_daily_dir: Path = RAW_DAILY,
    mexec_by_code: dict[str, pd.DataFrame] | None = None,
    allow_unsettled: bool = True,
    max_mkt_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """从日线与 5 分钟执行价构造 T+1 买点与 100% 因果的 causal_trail 结算表。

    参数
        allow_unsettled:
            - False（训练模式）：仅保留已完成 T+2/T+3 结算的行
            - True（增量追踪模式）：同时保留 T+1 已开盘但尚未到达 T+2/T+3 出场日的在途行
              （is_settled=False, net_p30_trail=NaN, exit_date_trail=NaT），待次日盘后自动补结算
    """
    if mexec_by_code is None:
        mexec_fp = PROC / "minute_exec_prices.parquet"
        mexec = pd.read_parquet(mexec_fp)
        mexec["code"] = mexec["code"].astype(str).str.zfill(6)
        mexec["date"] = pd.to_datetime(mexec["date"])
        mexec_by_code = {k: g.set_index("date") for k, g in mexec.groupby("code", sort=False)}

    daily_cache: dict[str, pd.DataFrame] = {}
    inferred_max: pd.Timestamp | None = None
    for code in sorted(set(str(c).zfill(6) for c in codes)):
        fp = raw_daily_dir / f"{code}.parquet"
        if not fp.exists() or code not in mexec_by_code:
            continue
        d = pd.read_parquet(fp, columns=["date", "open", "high", "low", "close", "preclose"])
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        for col in ("open", "high", "low", "close", "preclose"):
            d[col] = pd.to_numeric(d[col], errors="coerce")
        if len(d):
            d_max = d["date"].max()
            if inferred_max is None or d_max > inferred_max:
                inferred_max = d_max
        daily_cache[code] = d

    if max_mkt_date is None:
        max_mkt_date = inferred_max

    parts = []
    for code, d in daily_cache.items():
        d = d.join(mexec_by_code[code], on="date", how="left")

        pre_np = d["preclose"].to_numpy(float)
        lp5, ld5 = _lu(pre_np, 0.05), _ld(pre_np, 0.05)
        yizi_5 = (d["open"] == d["close"]) & (d["high"] == d["low"]) & (d["date"] < "2026-07-06") & (
            ((d["close"] - lp5).abs() <= TOL) | ((d["close"] - ld5).abs() <= TOL)
        )
        max60 = pd.concat([
            (d["high"] / d["preclose"] - 1.0).abs(),
            (d["low"] / d["preclose"] - 1.0).abs(),
        ], axis=1).max(axis=1).rolling(60, min_periods=25).max()
        hist_st = ((max60 <= 0.053) & (d["date"] < "2026-07-06")) | pd.Series(yizi_5).rolling(30, min_periods=1).max().astype(bool)
        st_t = hist_st | hist_st.shift(-1).fillna(False)

        d1, d2, d3 = d["date"].shift(-1), d["date"].shift(-2), d["date"].shift(-3)
        o1, c1, pc1 = d["open"].shift(-1), d["close"].shift(-1), d["preclose"].shift(-1)
        o2, h2, c2, pc2 = (d[k].shift(-2) for k in ("open", "high", "close", "preclose"))
        o3, pc3 = d["open"].shift(-3), d["preclose"].shift(-3)
        p0930_1 = d["px_0930_open"].shift(-1)
        p0935_2 = d["px_0935_close"].shift(-2)
        vw10_2 = d["px_1000_vwap"].shift(-2).fillna((o2 + c2) / 2.0)

        lp1, ld1 = _lu(pc1.to_numpy(float)), _ld(pc1.to_numpy(float))
        lp2, ld2 = _lu(pc2.to_numpy(float)), _ld(pc2.to_numpy(float))

        with np.errstate(invalid="ignore", divide="ignore"):
            ex1 = ((o1 / pc1 - 1).abs() > 0.12) | ((c1 / pc1 - 1).abs() > 0.12)
            ex2 = ((o2 / pc2 - 1).abs() > 0.12) | ((c2 / pc2 - 1).abs() > 0.12)
            ex3 = (o3 / pc3 - 1).abs() > 0.12

            ok_t1 = d1.notna() & ((d1 - d["date"]).dt.days <= 10) & (~ex1) & (o1 > 0) & (pc1 > 0)
            ok_t2 = ok_t1 & d2.notna() & ((d2 - d["date"]).dt.days <= 15) & (~ex2) & (o2 > 0) & (pc2 > 0)

            t2_dt = ok_t2.to_numpy(bool) & (h2.to_numpy(float) <= ld2 + TOL)
            has_t3 = (d3.notna() & (~ex3) & (o3 > 0) & ((d3 - d2).dt.days <= 10)).to_numpy(bool)
            zt_0935_2 = (ok_t2 & p0935_2.notna()).to_numpy(bool) & (p0935_2.to_numpy(float) >= lp2 - TOL)
            zt_c1 = ok_t1.to_numpy(bool) & (c1.to_numpy(float) >= lp1 - TOL)
            zt_c2 = ok_t2.to_numpy(bool) & (c2.to_numpy(float) >= lp2 - TOL)
            hold_to_c2 = zt_c1 | zt_0935_2
            needs_t3 = ok_t2.to_numpy(bool) & (t2_dt | (hold_to_c2 & zt_c2))

            if max_mkt_date is not None:
                # 若 T+2 恰好为最新交易日且规则要求顺延 T+3 开盘，必须标为未结算而非强行按 T+2 收盘提前结算
                waiting_t3 = needs_t3 & d3.isna().to_numpy(bool) & (d2 >= max_mkt_date).fillna(False).to_numpy(bool)
            else:
                waiting_t3 = np.zeros(len(d), dtype=bool)

            is_settled = ok_t2.to_numpy(bool) & (~waiting_t3)
            use_t3 = is_settled & ((t2_dt & has_t3) | (hold_to_c2 & zt_c2 & has_t3))
            exit_px_raw = np.where(t2_dt & has_t3, o3, np.where(hold_to_c2, np.where(zt_c2 & has_t3, o3, c2), vw10_2))
            exit_trail = np.where(is_settled, exit_px_raw, np.nan)

            exit_dt = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
            exit_dt.loc[is_settled & (~use_t3)] = d2.loc[is_settled & (~use_t3)]
            exit_dt.loc[use_t3] = d3.loc[use_t3]

            p0930_np = p0930_1.to_numpy(float)
            net_p30_trail = np.where(
                is_settled & np.isfinite(p0930_np) & (p0930_np > 0) & np.isfinite(exit_trail),
                ((exit_trail / p0930_np) * (1.0 - COST) - 1.0) * 100.0,
                np.nan,
            )

        keep = ok_t1 if allow_unsettled else pd.Series(is_settled, index=d.index)
        sub = pd.DataFrame({
            "代码": code,
            "上榜日": d["date"],
            "hist_st": st_t.astype(int),
            "buy_date": d1,
            "pc1": pc1,
            "o1": o1,
            "p0930_1": p0930_1,
            "lp1": lp1,
            "ld1": ld1,
            "exit_trail": exit_trail,
            "exit_date_trail": exit_dt,
            "net_p30_trail": net_p30_trail,
            "is_settled": is_settled,
        })
        parts.append(sub.loc[keep])

    if not parts:
        return pd.DataFrame(columns=[
            "代码", "上榜日", "hist_st", "buy_date", "pc1", "o1", "p0930_1",
            "lp1", "ld1", "exit_trail", "exit_date_trail", "net_p30_trail", "is_settled",
        ])
    out = pd.concat(parts, ignore_index=True)
    out["上榜日"] = pd.to_datetime(out["上榜日"])
    out["buy_date"] = pd.to_datetime(out["buy_date"])
    out["exit_date_trail"] = pd.to_datetime(out["exit_date_trail"])
    out["filled_le3"] = (
        (out["o1"] <= out["pc1"] * 1.03 + 1e-6)
        & (out["o1"] < out["lp1"] - TOL)
        & (out["o1"] > out["ld1"] + TOL)
        & out["p0930_1"].notna()
    )
    out["t1_gap"] = (out["o1"] / out["pc1"] - 1.0) * 100.0
    return out


def load_combined_oos_tracking(
    oos_fp: Path = LAB29_OOS,
    track_fp: Path = LIVE_TRACK_PATH,
) -> pd.DataFrame:
    """无缝拼接 lab29 样本外基准表（不可变）与盘后增量追踪表 v2_live_tracking.parquet。"""
    frames = []
    base_max: pd.Timestamp | None = None

    if oos_fp.exists():
        base = pd.read_parquet(oos_fp).copy()
        base["代码"] = base["代码"].astype(str).str.zfill(6)
        base["上榜日"] = pd.to_datetime(base["上榜日"])
        base["buy_date"] = pd.to_datetime(base["buy_date"])
        base["exit_date_trail"] = pd.to_datetime(base["exit_date_trail"])
        if "is_settled" not in base.columns:
            base["is_settled"] = base["net_p30_trail"].notna()
        if len(base):
            base_max = base["上榜日"].max()
        frames.append(base)

    if track_fp.exists():
        trk = pd.read_parquet(track_fp).copy()
        if len(trk):
            trk["代码"] = trk["代码"].astype(str).str.zfill(6)
            trk["上榜日"] = pd.to_datetime(trk["上榜日"])
            trk["buy_date"] = pd.to_datetime(trk["buy_date"])
            trk["exit_date_trail"] = pd.to_datetime(trk["exit_date_trail"])
            if "is_settled" not in trk.columns:
                trk["is_settled"] = trk["net_p30_trail"].notna()
            if base_max is not None:
                trk = trk[trk["上榜日"] > base_max].copy()
            if len(trk):
                frames.append(trk)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined.sort_values(["上榜日", "代码"]).drop_duplicates(["上榜日", "代码"], keep="last").reset_index(drop=True)
    return combined


def _causal_q180_and_iso(
    hist_df: pd.DataFrame,
    day_dt: pd.Timestamp,
    day_s_master: np.ndarray,
    fallback_iso: IsotonicRegression | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """基于严格在 day_dt 之前已结算的最近 180 交易日样本计算因果滚动分位 q180 与校准概率。"""
    settled_hist = hist_df[
        (hist_df["上榜日"] < day_dt)
        & hist_df["exit_date_trail"].notna()
        & (hist_df["exit_date_trail"] < day_dt)
        & hist_df["s_master"].notna()
    ]
    if len(settled_hist) < 200:
        settled_hist = hist_df[(hist_df["上榜日"] < day_dt) & hist_df["s_master"].notna()]

    hdays = np.sort(settled_hist["上榜日"].unique())[-QROLL_WINDOW_DAYS:]
    ref = settled_hist[settled_hist["上榜日"].isin(hdays)]
    hs = np.sort(ref["s_master"].dropna().to_numpy(float))
    if len(hs) == 0:
        q180 = np.full(len(day_s_master), np.nan)
    else:
        q180 = np.searchsorted(hs, day_s_master, side="right") / float(len(hs))

    ref_cal = ref.dropna(subset=["s_master", "net_p30_trail"])
    if len(ref_cal) >= 500:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(ref_cal["s_master"].to_numpy(float), (ref_cal["net_p30_trail"] > 1.0).astype(float).to_numpy())
        p_cal = iso.predict(np.nan_to_num(day_s_master, nan=0.0))
    elif fallback_iso is not None:
        p_cal = fallback_iso.predict(np.nan_to_num(day_s_master, nan=0.0))
    else:
        p_cal = np.full(len(day_s_master), np.nan)
    return q180, p_cal


def update_v2_live_tracking(
    bundle_path: Path = BUNDLE_PATH,
    oos_fp: Path = LAB29_OOS,
    track_fp: Path = LIVE_TRACK_PATH,
    dataset_fp: Path = PROC / "dataset_v1.parquet",
    raw_daily_dir: Path = RAW_DAILY,
    force_rescore: bool = False,
) -> dict[str, Any]:
    """盘后增量滚动追踪：对 lab29 之后的新增日用冻结 V2 模型打分并按 causal_trail 自动结算。

    严格防泄漏保证
        1. 已写入 v2_live_tracking.parquet 的历史日保留原始冻结模型打分（s_master/q180/rank_score），
           即使未来季度重训模型也不会事后篡改历史前向得分；
        2. 仅对未结算在途行（is_settled=False）补充次日到达的 exit_date_trail / net_p30_trail；
        3. 每个新增日的 q180 与校准概率仅使用严格结算早于该日的最近 180 交易日样本。
    """
    t0 = time.time()
    if not bundle_path.exists() or not dataset_fp.exists():
        return {
            "n_new_days": 0, "n_new_rows": 0, "n_newly_settled": 0,
            "total_live_rows": 0, "max_scored_date": "", "max_settled_date": "",
            "elapsed_sec": 0.0,
        }

    bundle = joblib.load(bundle_path)
    base_df = pd.read_parquet(oos_fp) if oos_fp.exists() else pd.DataFrame()
    if len(base_df):
        base_df["上榜日"] = pd.to_datetime(base_df["上榜日"])
        base_df["exit_date_trail"] = pd.to_datetime(base_df["exit_date_trail"])
        base_max = base_df["上榜日"].max()
    else:
        base_max = pd.Timestamp("1990-01-01")

    if track_fp.exists() and not force_rescore:
        track_df = pd.read_parquet(track_fp).copy()
        track_df["代码"] = track_df["代码"].astype(str).str.zfill(6)
        track_df["上榜日"] = pd.to_datetime(track_df["上榜日"])
        track_df["buy_date"] = pd.to_datetime(track_df["buy_date"])
        track_df["exit_date_trail"] = pd.to_datetime(track_df["exit_date_trail"])
        if "is_settled" not in track_df.columns:
            track_df["is_settled"] = track_df["net_p30_trail"].notna()
        track_df = track_df[track_df["上榜日"] > base_max].copy()
    else:
        track_df = pd.DataFrame(columns=TRACK_COLS)

    ds = pd.read_parquet(dataset_fp)
    ds["代码"] = ds["代码"].astype(str).str.zfill(6)
    ds["上榜日"] = pd.to_datetime(ds["上榜日"])
    ds_post = ds[(ds["上榜日"] > base_max) & ds["y_limit"].notna()].copy()

    already_dates = set(track_df["上榜日"].dropna().unique()) if len(track_df) else set()
    pending_mask = (~track_df["is_settled"].astype(bool)) if len(track_df) else pd.Series(dtype=bool)
    pending_dates = set(track_df.loc[pending_mask, "上榜日"].unique()) if len(track_df) else set()
    new_dates = sorted(set(ds_post["上榜日"].unique()) - already_dates)

    if not new_dates and not pending_dates:
        settled_part = track_df[track_df["is_settled"].astype(bool)] if len(track_df) else track_df
        return {
            "n_new_days": 0,
            "n_new_rows": 0,
            "n_newly_settled": 0,
            "total_live_rows": int(len(track_df)),
            "max_scored_date": str(track_df["上榜日"].max().date()) if len(track_df) else "",
            "max_settled_date": str(settled_part["上榜日"].max().date()) if len(settled_part) else "",
            "elapsed_sec": round(time.time() - t0, 2),
        }

    # 仅针对待打分或待结算涉及的标的构建日线+分钟结算表（耗时 <1 秒）
    need_codes = set()
    if new_dates:
        need_codes |= set(ds_post.loc[ds_post["上榜日"].isin(new_dates), "代码"].unique())
    if pending_dates:
        need_codes |= set(track_df.loc[pending_mask, "代码"].unique())

    settle_tbl = build_t1_and_causal_settlement(
        sorted(need_codes),
        raw_daily_dir=raw_daily_dir,
        allow_unsettled=True,
    )

    # 1) 优先更新已打分但尚未结算的在途行（绝不改动原始 s_master / q180 / rank_score）
    n_newly_settled = 0
    if len(track_df) and pending_dates and len(settle_tbl):
        st_sub = settle_tbl[["代码", "上榜日", "exit_date_trail", "net_p30_trail", "is_settled", "o1", "pc1"]].drop_duplicates(["代码", "上榜日"])
        pend_idx = track_df.index[~track_df["is_settled"].astype(bool)]
        pend_view = track_df.loc[pend_idx, ["代码", "上榜日"]].merge(st_sub, on=["代码", "上榜日"], how="left")
        pend_view.index = pend_idx
        now_settled = pend_view["is_settled"].fillna(False).astype(bool)
        if now_settled.any():
            upd_idx = pend_view.index[now_settled]
            track_df.loc[upd_idx, "exit_date_trail"] = pend_view.loc[upd_idx, "exit_date_trail"]
            track_df.loc[upd_idx, "net_p30_trail"] = pend_view.loc[upd_idx, "net_p30_trail"]
            track_df.loc[upd_idx, "is_settled"] = True
            for px_c in ("o1", "pc1"):
                miss = track_df.loc[upd_idx, px_c].isna()
                if miss.any():
                    track_df.loc[upd_idx[miss], px_c] = pend_view.loc[upd_idx[miss], px_c]
            n_newly_settled = int(now_settled.sum())

    # 2) 对全新未打分交易日执行冻结 V2 打分与严格因果 q180 滚动校准
    new_frames = []
    if new_dates and len(settle_tbl):
        ds_new = ds_post[ds_post["上榜日"].isin(new_dates)].copy()
        ds_new = _attach_all_t_features(ds_new)

        t1_sec_fp = PROC / "sector_t1_auction.parquet"
        if t1_sec_fp.exists():
            t1_sec = pd.read_parquet(t1_sec_fp)
            t1_sec["代码"] = t1_sec["代码"].astype(str).str.zfill(6)
            t1_sec["上榜日"] = pd.to_datetime(t1_sec["上榜日"])
            drop_c = [c for c in T1_SECTOR_AUCTION_FEATURES if c in ds_new.columns]
            if drop_c:
                ds_new = ds_new.drop(columns=drop_c)
            ds_new = ds_new.merge(
                t1_sec[["代码", "上榜日"] + [c for c in T1_SECTOR_AUCTION_FEATURES if c in t1_sec.columns]],
                on=["代码", "上榜日"], how="left",
            )

        r_str = ds_new["reason_all"].astype(str) if "reason_all" in ds_new.columns else ds_new["上榜原因"].astype(str)
        r_clean = r_str.str.replace("非ST、*ST", "", regex=False).str.replace("非ST", "", regex=False)
        ds_new["st_reason"] = r_clean.str.contains(r"ST|12%", case=False, na=False).astype(int)

        ds_new = ds_new.merge(settle_tbl, on=["代码", "上榜日"], how="inner")
        ds_new = ds_new[(ds_new["st_reason"] == 0) & (ds_new["hist_st"] == 0) & ds_new["filled_le3"]].reset_index(drop=True)

        if len(ds_new):
            ds_new = _attach_t1_lhb_auction_features(ds_new)
            scored_new = _score_with_bundle(ds_new, bundle)
            scored_new["quarter"] = "LIVE"
            scored_new["model_version"] = bundle.get("version", "v2.0_2slot25")
            scored_new["model_cutoff"] = bundle.get("cutoff_date", "")

            # 按时间顺序逐日做严格因果 180 日滚动分位与 Isotonic 概率校准
            hist_cols = ["上榜日", "exit_date_trail", "s_master", "net_p30_trail"]
            hist_pool = pd.concat(
                [df_h[hist_cols] for df_h in (base_df, track_df) if len(df_h)],
                ignore_index=True,
            ) if (len(base_df) or len(track_df)) else pd.DataFrame(columns=hist_cols)

            for day_dt in sorted(scored_new["上榜日"].unique()):
                mask_d = scored_new["上榜日"] == day_dt
                s_arr = scored_new.loc[mask_d, "s_master"].to_numpy(float)
                q_arr, cal_arr = _causal_q180_and_iso(hist_pool, pd.Timestamp(day_dt), s_arr, bundle.get("iso_prob"))
                scored_new.loc[mask_d, "q180"] = q_arr
                scored_new.loc[mask_d, "p_joint_ens_cal"] = np.where(
                    np.isfinite(cal_arr), cal_arr, scored_new.loc[mask_d, "p_joint_ens"].to_numpy(float)
                )
                hist_pool = pd.concat([hist_pool, scored_new.loc[mask_d, hist_cols]], ignore_index=True)

            for c in TRACK_COLS:
                if c not in scored_new.columns:
                    scored_new[c] = np.nan
            new_frames.append(scored_new[TRACK_COLS])

    n_new_rows = int(sum(len(f) for f in new_frames))
    n_new_days = int(len({d for f in new_frames for d in f["上榜日"].unique()}))

    all_parts = [f for f in ([track_df] + new_frames) if len(f)]
    if all_parts:
        out_df = pd.concat(all_parts, ignore_index=True)
        out_df = out_df.sort_values(["上榜日", "代码"]).drop_duplicates(["上榜日", "代码"], keep="last").reset_index(drop=True)
        out_df.to_parquet(track_fp, index=False)
    else:
        out_df = track_df

    settled_part = out_df[out_df["is_settled"].astype(bool)] if len(out_df) else out_df
    return {
        "n_new_days": n_new_days,
        "n_new_rows": n_new_rows,
        "n_newly_settled": n_newly_settled,
        "total_live_rows": int(len(out_df)),
        "max_scored_date": str(out_df["上榜日"].max().date()) if len(out_df) else "",
        "max_settled_date": str(settled_part["上榜日"].max().date()) if len(settled_part) else "",
        "elapsed_sec": round(time.time() - t0, 2),
    }


def compute_oos_2slot_summary(
    oos_fp: Path = LAB29_OOS,
    track_fp: Path = LIVE_TRACK_PATH,
) -> dict[str, Any]:
    """从 lab29 样本外基准表 + 盘后增量追踪表计算 2 槽 × 25% 真实占资绩效与净值曲线。"""
    d = load_combined_oos_tracking(oos_fp=oos_fp, track_fp=track_fp)
    if d.empty:
        return {}

    if "q180" not in d.columns:
        d["q180"] = np.nan

    # 1) Lab29 历史季度保留原始按季严格 180 日滚动口径（与 29 号实验报告逐笔一致）
    non_live = d["quarter"].astype(str) != "LIVE"
    for q in sorted(d.loc[non_live, "quarter"].dropna().unique()):
        m = (d["quarter"] == q) & non_live
        qs = d.loc[m, "上榜日"].min()
        h = d[(d["上榜日"] < qs) & d["exit_date_trail"].notna() & (d["exit_date_trail"] < qs)]
        if len(h) < 500:
            continue
        hdays = np.sort(h["上榜日"].unique())[-QROLL_WINDOW_DAYS:]
        hs = np.sort(h[h["上榜日"].isin(hdays)]["s_master"].dropna().to_numpy(float))
        if len(hs):
            d.loc[m, "q180"] = np.searchsorted(hs, d.loc[m, "s_master"].to_numpy(float), side="right") / float(len(hs))

    # 2) LIVE 增量日若缺失 q180 则按严格因果逐日补算
    live_miss = (d["quarter"].astype(str) == "LIVE") & d["q180"].isna()
    if live_miss.any():
        for day_dt in sorted(d.loc[live_miss, "上榜日"].unique()):
            md = live_miss & (d["上榜日"] == day_dt)
            q_arr, _ = _causal_q180_and_iso(d, pd.Timestamp(day_dt), d.loc[md, "s_master"].to_numpy(float))
            d.loc[md, "q180"] = q_arr

    ev_all = d[d["上榜日"] >= "2023-01-01"].copy()
    ev_settled = ev_all[ev_all["net_p30_trail"].notna() & ev_all["exit_date_trail"].notna()].copy()

    sub = ev_settled[(ev_settled["q180"] >= QROLL_THR) & (ev_settled["t1_gap"] <= GAP_CAP_PCT)]
    picks = sub.sort_values(["上榜日", "rank_score"], ascending=[True, False]).groupby("上榜日").head(TOP_K)
    p = picks.dropna(subset=["net_p30_trail", "buy_date", "exit_date_trail"]).sort_values(["buy_date", "上榜日"])

    all_days = sorted(set(p["buy_date"].unique()) | set(p["exit_date_trail"].unique()))
    by_buy = {dt: grp for dt, grp in p.groupby("buy_date", sort=True)}
    equity = 1.0
    active: list[tuple[pd.Timestamp, float, float]] = []
    exec_rows = []
    eq_curve = []

    for dt in all_days:
        still = []
        for ex_d, alloc, rf in active:
            if ex_d < dt:
                equity += alloc * rf
            else:
                still.append((ex_d, alloc, rf))
        active = still

        free = MAX_SLOTS - len(active)
        dc = by_buy.get(dt)
        if dc is not None and free > 0:
            for _, row in dc.iloc[:free].iterrows():
                alloc = equity * (BASE_SLOT_PCT / 100.0)
                rf = float(row["net_p30_trail"]) / 100.0
                active.append((row["exit_date_trail"], alloc, rf))
                exec_rows.append((row["上榜日"], float(row["net_p30_trail"])))

        still2 = []
        for ex_d, alloc, rf in active:
            if ex_d <= dt:
                equity += alloc * rf
            else:
                still2.append((ex_d, alloc, rf))
        active = still2
        eq_curve.append((dt, equity))

    for _, alloc, rf in active:
        equity += alloc * rf
    if eq_curve:
        eq_curve[-1] = (eq_curve[-1][0], equity)

    edf = pd.DataFrame(eq_curve, columns=["date", "eq"]).set_index("date")
    latest_exit_ts = ev_settled["exit_date_trail"].max() if len(ev_settled) else edf.index.max()
    curve_end = max(edf.index.max(), latest_exit_ts) if pd.notna(latest_exit_ts) else edf.index.max()
    full_idx = pd.bdate_range(edf.index.min(), curve_end)
    eq_s = edf["eq"].reindex(full_idx).ffill().fillna(1.0)
    dr = eq_s.pct_change().dropna()
    n_years = max((curve_end - edf.index.min()).days / 365.25, 0.25)
    cagr = (equity ** (1.0 / n_years) - 1.0) * 100.0
    mdd = float((eq_s / eq_s.cummax() - 1.0).min() * 100.0)
    sharpe = float(dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 1e-12 else 0.0
    calmar = cagr / abs(mdd) if mdd < -1e-6 else 0.0

    ex_df = pd.DataFrame(exec_rows, columns=["上榜日", "ret"])
    rets = ex_df["ret"].to_numpy(float)

    # 抽样约 100 个等步长净值点，并显式锚定精确终点日期（避免 resample("2W") 产生未来周日标签）
    step = max(1, len(eq_s) // 100)
    sampled = eq_s.iloc[::step].copy()
    if sampled.index[-1] != eq_s.index[-1]:
        sampled.loc[eq_s.index[-1]] = eq_s.iloc[-1]
    sparkline = [{"date": str(dt.date()), "eq": round(float(v), 4)} for dt, v in sampled.items()]

    # 最新 180 已结算交易日 s_master 分布（供 09:25 实时滚动 q180 校准）
    latest_settled_days = np.sort(ev_settled["上榜日"].unique())[-QROLL_WINDOW_DAYS:]
    ref_df = ev_settled[ev_settled["上榜日"].isin(latest_settled_days)]
    q180_ref = np.sort(ref_df["s_master"].dropna().to_numpy(float))

    # 最近 20 个已打分交易日触发率（供 Layer 4 漂移检测）
    last20 = np.sort(ev_all["上榜日"].unique())[-20:]
    trig20 = float((ev_all[ev_all["上榜日"].isin(last20)]["q180"] >= QROLL_THR).mean()) if len(last20) else 0.0

    n_live_days = int(ev_all.loc[ev_all["quarter"].astype(str) == "LIVE", "上榜日"].nunique())

    return {
        "n_trades": int(len(rets)),
        "win_rate": round(float((rets > 0).mean() * 100.0), 1),
        "mean_ret": round(float(rets.mean()), 2),
        "median_ret": round(float(np.median(rets)), 2),
        "cagr": round(float(cagr), 1),
        "mdd": round(float(mdd), 1),
        "sharpe": round(float(sharpe), 2),
        "calmar": round(float(calmar), 2),
        "final_eq": round(float(equity), 3),
        "sparkline": sparkline,
        "q180_ref": q180_ref,
        "settled_returns": rets,
        "equity_values": eq_s.to_numpy(float),
        "recent_candidates": ev_settled,
        "all_candidates": ev_all,
        "recent_trigger_rate": trig20,
        "latest_oos_date": str(ev_all["上榜日"].max().date()),
        "latest_settled_date": str(ev_settled["上榜日"].max().date()) if len(ev_settled) else "",
        "latest_exit_date": str(pd.Timestamp(curve_end).date()),
        "n_live_days": n_live_days,
    }


def train_and_freeze_v2_bundle(save_path: Path = BUNDLE_PATH) -> dict[str, Any]:
    """训练最新一季冻结 V2 双轨异质集成模型并落盘（含最新 180 日滚动校准参考分布）。"""
    t0 = time.time()
    df = pd.read_parquet(PROC / "dataset_v1.parquet")
    df["代码"] = df["代码"].astype(str).str.zfill(6)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    df = df[df["y_limit"].notna()].sort_values(["上榜日", "代码"]).reset_index(drop=True)

    base_feats = [
        c for c in available_features(df)
        if not c.startswith("y_") and c not in ("ret_t1", "gap", "intraday", "y_open_profit", "can_buy")
    ]
    df = _attach_all_t_features(df)

    # 合并 T+1 09:25 板块竞价特征
    t1_sec = pd.read_parquet(PROC / "sector_t1_auction.parquet")
    t1_sec["代码"] = t1_sec["代码"].astype(str).str.zfill(6)
    t1_sec["上榜日"] = pd.to_datetime(t1_sec["上榜日"])
    df = df.merge(t1_sec[["代码", "上榜日"] + T1_SECTOR_AUCTION_FEATURES], on=["代码", "上榜日"], how="left")

    # 精准剔除历史隐性 ST
    r_str = df["reason_all"].astype(str) if "reason_all" in df.columns else df["上榜原因"].astype(str)
    r_clean = r_str.str.replace("非ST、*ST", "", regex=False).str.replace("非ST", "", regex=False)
    df["st_reason"] = r_clean.str.contains(r"ST|12%", case=False, na=False).astype(int)

    # 对齐分钟执行价与已结算 causal_trail 标签
    settle = build_t1_and_causal_settlement(sorted(df["代码"].unique()), allow_unsettled=False)
    df = df.merge(settle, on=["代码", "上榜日"], how="inner")
    df = df[(df["st_reason"] == 0) & (df["hist_st"] == 0)].reset_index(drop=True)
    df = _attach_t1_lhb_auction_features(df)

    cols_map = _build_feature_columns(base_feats)
    f_joint = cols_map["joint_cols"]
    f_mkt = cols_map["mkt_auc_cols"]
    f_stock = cols_map["stock_auc_cols"]

    tr_all = df[df["filled_le3"] & df["net_p30_trail"].notna()].copy()
    dates_all = np.sort(tr_all["上榜日"].unique())
    cutoff = dates_all[-EMBARGO] if len(dates_all) > EMBARGO else dates_all[-1]
    tr = tr_all[tr_all["上榜日"] <= cutoff].copy()

    w = _decay_weights(tr["上榜日"], cutoff)
    y_bin1 = (tr["net_p30_trail"] > 1.0).astype(float).to_numpy()
    y_cont = tr["net_p30_trail"].clip(-12.0, 18.0).to_numpy(float)

    # 1) M_joint 异质集成
    m_j_lgb = lgb.train(PARAMS_LGB_CLS, lgb.Dataset(tr[f_joint], label=y_bin1, weight=w), num_boost_round=400)
    m_j_hgb = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.03, max_depth=4, min_samples_leaf=100,
        l2_regularization=15.0, random_state=42,
    ).fit(tr[f_joint].to_numpy(dtype=float), y_bin1.astype(int), sample_weight=w)
    m_j_lr = _fit_linear_cls(tr[f_joint], y_bin1.astype(int), w, C=0.02)
    m_j_hub = lgb.train(PARAMS_LGB_REG, lgb.Dataset(tr[f_joint], label=y_cont, weight=w), num_boost_round=400)

    # 2) M_timing 日级市场择时
    day_tbl = tr.groupby("上榜日", as_index=False).agg(
        day_mean_ret=("net_p30_trail", "mean"),
        **{c: (c, "first") for c in f_mkt},
    ).sort_values("上榜日").reset_index(drop=True)
    w_day = _decay_weights(day_tbl["上榜日"], cutoff)
    y_day_good = (day_tbl["day_mean_ret"] > 0.0).astype(float).to_numpy()
    mt_lgb = lgb.train(PARAMS_LGB_TIMING, lgb.Dataset(day_tbl[f_mkt], label=y_day_good, weight=w_day), num_boost_round=180)
    mt_lr = _fit_linear_cls(day_tbl[f_mkt], y_day_good.astype(int), w_day, C=0.05)

    # 3) M_stock 纯截面个股排序集成
    tr["day_mean"] = tr.groupby("上榜日")["net_p30_trail"].transform("mean")
    tr["y_excess"] = (tr["net_p30_trail"] - tr["day_mean"]).clip(-12.0, 15.0)
    y_ex = tr["y_excess"].to_numpy(float)
    y_ex_bin = (tr["y_excess"] > 0.5).astype(float).to_numpy()
    ms_hub = lgb.train(PARAMS_LGB_REG, lgb.Dataset(tr[f_stock], label=y_ex, weight=w), num_boost_round=350)
    tr_q, grp_q = build_query(tr)
    w_q = _decay_weights(tr_q["上榜日"], cutoff)
    ex_q = tr_q["y_excess"].to_numpy(float)
    rel_q = np.select([ex_q >= 6.0, ex_q >= 2.5, ex_q >= 0.5, ex_q >= -2.0], [4, 3, 2, 1], 0).astype(np.int32)
    ms_rk = lgb.train(PARAMS_LGB_RANK, lgb.Dataset(tr_q[f_stock], label=rel_q, group=grp_q, weight=w_q), num_boost_round=350)
    ms_hgb = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=200, learning_rate=0.03, max_depth=4,
        min_samples_leaf=100, l2_regularization=15.0, random_state=100,
    ).fit(tr[f_stock].to_numpy(dtype=float), y_ex, sample_weight=w)
    ms_rdg = _fit_linear_reg(tr[f_stock], y_ex, w, alpha=800.0)
    ms_cls = lgb.train(PARAMS_LGB_CLS, lgb.Dataset(tr[f_stock], label=y_ex_bin, weight=w), num_boost_round=350)

    # 从合并后的最新已结算 OOS 预测表提取 180 天滚动分位参考分布与 Isotonic 校准器
    oos_summary = compute_oos_2slot_summary(LAB29_OOS, LIVE_TRACK_PATH)
    q180_ref = oos_summary.get("q180_ref")
    iso_prob = None
    odf = load_combined_oos_tracking(LAB29_OOS, LIVE_TRACK_PATH)
    if len(odf):
        settled_odf = odf.dropna(subset=["s_master", "net_p30_trail"])
        last_days = np.sort(settled_odf["上榜日"].unique())[-QROLL_WINDOW_DAYS:]
        ref = settled_odf[settled_odf["上榜日"].isin(last_days)]
        if len(ref) >= 500:
            iso_prob = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso_prob.fit(ref["s_master"].to_numpy(float), (ref["net_p30_trail"] > 1.0).astype(float).to_numpy())

    bundle = {
        "version": "v2.0_2slot25",
        "trained_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cutoff_date": str(pd.Timestamp(cutoff).date()),
        "n_train": int(len(tr)),
        "cols": cols_map,
        "models": {
            "j_lgb": m_j_lgb, "j_hgb": m_j_hgb, "j_lr": m_j_lr, "j_hub": m_j_hub,
            "t_lgb": mt_lgb, "t_lr": mt_lr,
            "s_hub": ms_hub, "s_rk": ms_rk, "s_hgb": ms_hgb, "s_rdg": ms_rdg, "s_cls": ms_cls,
        },
        "q180_ref": q180_ref,
        "iso_prob": iso_prob,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    joblib.dump(bundle, save_path, compress=3)
    return bundle


def _score_with_bundle(
    df_in: pd.DataFrame,
    bundle: dict[str, Any],
    q180_ref_override: np.ndarray | None = None,
    iso_override: IsotonicRegression | None = None,
) -> pd.DataFrame:
    """用冻结 V2 模型对候选样本打分并做 180 日滚动分位与概率校准。"""
    out = df_in.copy()
    m = bundle["models"]
    f_joint = bundle["cols"]["joint_cols"]
    f_mkt = bundle["cols"]["mkt_auc_cols"]
    f_stock = bundle["cols"]["stock_auc_cols"]

    for c in set(f_joint) | set(f_mkt) | set(f_stock):
        if c not in out.columns:
            out[c] = np.nan

    Xj = out[f_joint].to_numpy(dtype=float)
    Xm = out[f_mkt].to_numpy(dtype=float)
    Xs = out[f_stock].to_numpy(dtype=float)

    out["p_j_lgb"] = m["j_lgb"].predict(out[f_joint])
    out["p_j_hgb"] = m["j_hgb"].predict_proba(Xj)[:, 1]
    out["p_j_lr"] = m["j_lr"].predict_proba(Xj)[:, 1]
    out["r_j_hub"] = m["j_hub"].predict(out[f_joint])
    out["p_joint_ens"] = 0.50 * out["p_j_lgb"] + 0.30 * out["p_j_hgb"] + 0.20 * out["p_j_lr"]

    out["p_timing"] = 0.50 * m["t_lgb"].predict(out[f_mkt]) + 0.50 * m["t_lr"].predict_proba(Xm)[:, 1]

    out["s_stk_hub"] = m["s_hub"].predict(out[f_stock])
    out["s_stk_rk"] = m["s_rk"].predict(out[f_stock])
    out["s_stk_hgb"] = m["s_hgb"].predict(Xs)
    out["s_stk_rdg"] = m["s_rdg"].predict(Xs)
    out["s_stk_cls"] = m["s_cls"].predict(out[f_stock])

    out["s_stock_ens"] = (
        0.30 * _zscore_by_day(out["s_stk_rk"], out["上榜日"]) +
        0.25 * _zscore_by_day(out["s_stk_hub"], out["上榜日"]) +
        0.20 * _zscore_by_day(out["s_stk_cls"], out["上榜日"]) +
        0.15 * _zscore_by_day(out["s_stk_hgb"], out["上榜日"]) +
        0.10 * _zscore_by_day(out["s_stk_rdg"], out["上榜日"])
    )
    out["s_master"] = (
        0.55 * ((out["p_joint_ens"] - 0.36) / 0.08) +
        0.25 * ((out["p_timing"] - 0.45) / 0.12) +
        0.20 * out["s_stock_ens"]
    )
    out["rank_score"] = (
        0.40 * _zscore_by_day(out["p_joint_ens"], out["上榜日"]) +
        0.35 * out["s_stock_ens"] +
        0.25 * _zscore_by_day(out["r_j_hub"], out["上榜日"])
    )

    qref = q180_ref_override if (q180_ref_override is not None and len(q180_ref_override) > 0) else bundle.get("q180_ref")
    if qref is not None and len(qref) > 0:
        out["q180"] = np.searchsorted(qref, out["s_master"].to_numpy(float), side="right") / float(len(qref))
    else:
        out["q180"] = np.nan

    iso = iso_override if iso_override is not None else bundle.get("iso_prob")
    if iso is not None:
        out["p_win1_cal"] = iso.predict(np.nan_to_num(out["s_master"].to_numpy(float), nan=0.0))
    else:
        out["p_win1_cal"] = out["p_joint_ens"]
    return out


def fetch_live_0925_quotes(codes: list[str], timeout: float = 8.0) -> pd.DataFrame:
    """并发拉取主板股票 09:25 实时开盘价与昨收（新浪批量行情接口，3,250 只约 1.5 秒）。"""
    def _to_sina(c: str) -> str:
        c = str(c).zfill(6)
        return f"sh{c}" if c.startswith(("6", "9")) else f"sz{c}"

    batches = [codes[i:i + 90] for i in range(0, len(codes), 90)]
    headers = {"Referer": "https://finance.sina.com.cn/", "User-Agent": "Mozilla/5.0"}

    def _pull(batch: list[str]) -> list[dict]:
        syms = ",".join(_to_sina(c) for c in batch)
        url = f"https://hq.sinajs.cn/list={syms}"
        r = requests.get(url, headers=headers, timeout=timeout)
        r.encoding = "gbk"
        rows = []
        for line in r.text.splitlines():
            if '="' not in line:
                continue
            head, body = line.split('="', 1)
            code = head.split("_")[-1][2:]
            body = body.rstrip('";')
            parts = body.split(",")
            if len(parts) < 32:
                continue
            try:
                name = parts[0]
                op = float(parts[1])
                pre = float(parts[2])
                cur = float(parts[3])
                dt = parts[30]
                tm = parts[31]
                rows.append({"代码": code, "实时名称": name, "open": op, "preclose": pre,
                             "price": cur, "quote_date": dt, "quote_time": tm})
            except ValueError:
                continue
        return rows

    all_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_pull, b) for b in batches]
        for fut in as_completed(futs):
            try:
                all_rows.extend(fut.result())
            except Exception:
                continue

    if not all_rows:
        return pd.DataFrame(columns=["代码", "实时名称", "open", "preclose", "price", "quote_date", "quote_time"])
    qdf = pd.DataFrame(all_rows).drop_duplicates("代码")
    with np.errstate(invalid="ignore", divide="ignore"):
        qdf["gap_pct"] = np.where((qdf["open"] > 0) & (qdf["preclose"] > 0),
                                  (qdf["open"] / qdf["preclose"] - 1.0) * 100.0, np.nan)
    return qdf


def run_0925_rescore(
    mode: str = "replay",
    save_signal: bool = True,
    auto_update_tracking: bool = True,
) -> dict[str, Any]:
    """执行 V2 策略 09:25 竞价重打分并过四层模型健康熔断。

    参数
        mode: "live"（09:25:05 实盘拉取全主板实时竞价）| "replay"（休市/盘后基于最新已追踪交易日安全回放）
        auto_update_tracking: replay 模式下若发现 dataset_v1 有未追踪新日或待结算在途单，自动先补齐增量追踪
    """
    t0 = time.time()
    if mode == "replay" and auto_update_tracking and BUNDLE_PATH.exists():
        update_v2_live_tracking()

    oos_stats = compute_oos_2slot_summary(LAB29_OOS, LIVE_TRACK_PATH)
    bundle = joblib.load(BUNDLE_PATH) if BUNDLE_PATH.exists() else None

    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    cutoff_date = bundle["cutoff_date"] if bundle else "2026-09-16"
    as_of_date = (
        pd.Timestamp.now().strftime("%Y-%m-%d")
        if mode == "live"
        else (oos_stats.get("latest_exit_date") or oos_stats.get("latest_oos_date") or pd.Timestamp.now().strftime("%Y-%m-%d"))
    )

    # --- 1. 生成待评分样本 ---
    mode_label = "09:25 实时盘口" if mode == "live" else "最新交易日回放（非实时盘口）"
    missing_rate = 0.0
    warnings_list: list[str] = []
    data_day = ""
    target_day = ""

    if mode == "live":
        if bundle is None:
            raise FileNotFoundError("未找到冻结模型 data/processed/v2_deploy_bundle.joblib，请先运行 24_train_v2_bundle.py")
        pend_fp = PROC / "pending_latest.parquet"
        if pend_fp.exists():
            cand = pd.read_parquet(pend_fp)
        else:
            ds = pd.read_parquet(PROC / "dataset_v1.parquet")
            ds["上榜日"] = pd.to_datetime(ds["上榜日"])
            cand = ds[ds["上榜日"] == ds["上榜日"].max()].copy()
            warnings_list.append("pending_latest.parquet 不存在，已退回 dataset_v1 最新交易日样本")

        cand = _attach_all_t_features(cand)
        # 剔除当日上榜原因含真实 ST 的行
        r_str = cand["reason_all"].astype(str) if "reason_all" in cand.columns else cand["上榜原因"].astype(str)
        r_clean = r_str.str.replace("非ST、*ST", "", regex=False).str.replace("非ST", "", regex=False)
        cand = cand[~r_clean.str.contains(r"ST|12%", case=False, na=False)].copy()
        data_day = str(pd.to_datetime(cand["上榜日"]).max().date())
        target_day = pd.Timestamp.now().strftime("%Y-%m-%d")

        # 拉取全主板 3,250 股 09:25 实时竞价开盘价
        smap = pd.read_parquet(SECTOR_MAP) if SECTOR_MAP.exists() else pd.DataFrame(columns=["代码", "行业"])
        smap["代码"] = smap["代码"].astype(str).str.zfill(6)
        all_codes = sorted({p.stem for p in RAW_DAILY.glob("*.parquet")} | set(cand["代码"]))
        quotes = fetch_live_0925_quotes(all_codes)
        valid_q = quotes[quotes["open"] > 0].copy()

        if len(valid_q) < 500:
            warnings_list.append(f"实时开盘行情有效数仅 {len(valid_q)} 只（可能尚未到 09:25 集合竞价出价时间）")
            missing_rate = 1.0
            scored = cand.head(0).copy()
        else:
            q_lp = _lu(valid_q["preclose"].to_numpy(float))
            q_ld = _ld(valid_q["preclose"].to_numpy(float))
            valid_q["is_zt_open"] = (valid_q["open"].to_numpy(float) >= q_lp - TOL).astype(float)
            valid_q["is_dt_open"] = (valid_q["open"].to_numpy(float) <= q_ld + TOL).astype(float)
            valid_q = valid_q.merge(smap[["代码", "行业"]].drop_duplicates("代码"), on="代码", how="left")

            mkt_all_gap = float(valid_q["gap_pct"].mean())
            mkt_all_zt = float(valid_q["is_zt_open"].sum())
            mkt_all_dt = float(valid_q["is_dt_open"].sum())

            sec_agg = valid_q.groupby("行业").agg(
                sec_sum=("gap_pct", "sum"), sec_cnt=("gap_pct", "count"), sec_zt=("is_zt_open", "sum")
            )

            cand = cand.merge(valid_q[["代码", "open", "preclose", "gap_pct", "is_zt_open", "is_dt_open", "行业"]],
                              on="代码", how="left")
            cand["o1"] = cand["open"]
            cand["pc1"] = cand["preclose"]
            cand["t1_gap"] = cand["gap_pct"]
            cand["lp1"] = _lu(cand["pc1"].fillna(0).to_numpy(float))
            cand["ld1"] = _ld(cand["pc1"].fillna(0).to_numpy(float))

            cand["t1_mkt_all_gap_mean"] = mkt_all_gap
            cand["t1_mkt_all_zt_open"] = mkt_all_zt
            cand["t1_mkt_all_dt_open"] = mkt_all_dt

            # 留一法同行业 09:25 竞价均跳空
            s_gaps, s_zts = [], []
            for ind, g0, z0 in zip(cand["行业"], cand["t1_gap"], cand["is_zt_open"].fillna(0)):
                if pd.notna(ind) and ind in sec_agg.index:
                    row_s = sec_agg.loc[ind]
                    n_oth = int(row_s["sec_cnt"]) - (1 if pd.notna(g0) else 0)
                    sg = (float(row_s["sec_sum"]) - (float(g0) if pd.notna(g0) else 0.0)) / n_oth if n_oth >= 1 else np.nan
                    sz = max(float(row_s["sec_zt"]) - float(z0), 0.0)
                    s_gaps.append(sg)
                    s_zts.append(sz)
                else:
                    s_gaps.append(np.nan)
                    s_zts.append(np.nan)
            cand["t1_sec_gap_mean"] = s_gaps
            cand["t1_sec_zt_open_cnt"] = s_zts
            cand["t1_sec_rel_gap"] = cand["t1_gap"] - cand["t1_sec_gap_mean"]
            cand["t1_peer_gap_mean"] = cand["t1_sec_gap_mean"]

            cand["t1_lhb_gap_mean"] = float(cand["t1_gap"].mean())
            cand["t1_lhb_gap_med"] = float(cand["t1_gap"].median())
            cand["t1_lhb_rel_gap"] = cand["t1_gap"] - cand["t1_lhb_gap_mean"]
            cand["t1_lhb_gap_rank"] = cand["t1_gap"].rank(pct=True)
            cand["t1_lhb_zt_open_ratio"] = float(cand["is_zt_open"].fillna(0).mean())
            cand["t1_lhb_dt_open_ratio"] = float(cand["is_dt_open"].fillna(0).mean())
            cand["t1_lhb_neg_ratio"] = float((cand["t1_gap"] < 0).mean())
            cand["t1_gap_vs_t_ret"] = cand["t1_gap"] - cand["f_pct_chg"] * 100.0
            cand["t1_gap_vs_mkt_all"] = cand["t1_gap"] - mkt_all_gap
            cand["t1_gap_vs_peer"] = cand["t1_gap"] - cand["t1_peer_gap_mean"]

            core_check_cols = ["t1_gap", "r_dt_count", "m_close_vwap_dev", "st_lhasa_buy_ratio", "sec_ret_mean"]
            missing_rate = float(cand[[c for c in core_check_cols if c in cand.columns]].isna().mean().mean())

            tradable = cand[
                cand["o1"].notna() & (cand["o1"] <= cand["pc1"] * 1.03 + 1e-6) &
                (cand["o1"] < cand["lp1"] - TOL) & (cand["o1"] > cand["ld1"] + TOL)
            ].copy()

            # 实时盘口使用最新已结算 180 日滚动参考分布，与盘后追踪 100% 同口径
            live_iso = None
            rc = oos_stats.get("recent_candidates")
            if rc is not None and len(rc):
                last_d = np.sort(rc["上榜日"].unique())[-QROLL_WINDOW_DAYS:]
                ref_c = rc[rc["上榜日"].isin(last_d)].dropna(subset=["s_master", "net_p30_trail"])
                if len(ref_c) >= 500:
                    live_iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                    live_iso.fit(ref_c["s_master"].to_numpy(float), (ref_c["net_p30_trail"] > 1.0).astype(float).to_numpy())

            scored = _score_with_bundle(
                tradable, bundle,
                q180_ref_override=oos_stats.get("q180_ref"),
                iso_override=live_iso,
            ) if len(tradable) else tradable
    else:
        # 回放模式：使用合并后的最新滚动追踪池（含 12-01 ~ 最新已打分日 12-23），严守逐日因果 q180
        ev = oos_stats["all_candidates"].copy()
        latest_all_dt = ev["上榜日"].max()
        last_dt = latest_all_dt
        day_df = ev[ev["上榜日"] == last_dt].copy()
        has_sig_latest = ((day_df["q180"] >= QROLL_THR) & (day_df["t1_gap"] <= GAP_CAP_PCT)).any()

        if has_sig_latest:
            settled_flag = day_df["net_p30_trail"].notna().any()
            mode_label = (
                f"最新交易日回放（{last_dt.date()}，已结算）"
                if settled_flag
                else f"最新交易日回放（{last_dt.date()}，持仓待 T+2 结算）"
            )
        else:
            sig_days = ev.loc[(ev["q180"] >= QROLL_THR) & (ev["t1_gap"] <= GAP_CAP_PCT), "上榜日"]
            if len(sig_days):
                last_dt = sig_days.max()
                day_df = ev[ev["上榜日"] == last_dt].copy()
                mode_label = f"最近信号日回放（{last_dt.date()}，最新交易日 {latest_all_dt.date()} 无新触发）"

        data_day = str(pd.Timestamp(last_dt).date())
        target_day = str(pd.to_datetime(day_df["buy_date"]).max().date()) if "buy_date" in day_df else data_day

        # 若缺少 o1/pc1（如早于 live tracking 的 lab29 历史行），从日线补齐展示挂单价
        need_px = ("o1" not in day_df.columns) or day_df["o1"].isna().any()
        if need_px:
            px_rows = []
            for code in day_df["代码"].unique():
                fp = RAW_DAILY / f"{code}.parquet"
                if fp.exists():
                    kd = pd.read_parquet(fp, columns=["date", "open", "close", "preclose"])
                    kd["date"] = pd.to_datetime(kd["date"])
                    hit = kd[kd["date"] == pd.to_datetime(target_day)]
                    if len(hit):
                        px_rows.append({"代码": code, "o1_fill": float(hit["open"].iloc[0]), "pc1_fill": float(hit["preclose"].iloc[0])})
            if px_rows:
                day_df = day_df.merge(pd.DataFrame(px_rows), on="代码", how="left")
                day_df["o1"] = day_df["o1"].fillna(day_df["o1_fill"]) if "o1" in day_df.columns else day_df["o1_fill"]
                day_df["pc1"] = day_df["pc1"].fillna(day_df["pc1_fill"]) if "pc1" in day_df.columns else day_df["pc1_fill"]
            else:
                if "o1" not in day_df.columns:
                    day_df["o1"] = np.nan
                if "pc1" not in day_df.columns:
                    day_df["pc1"] = np.nan

        day_df["p_win1_cal"] = day_df["p_joint_ens_cal"].fillna(day_df["p_joint_ens"])
        scored = day_df.copy()

    # --- 2. 强制执行四层模型健康硬熔断 ---
    health = evaluate_model_health(
        recent_candidates=oos_stats.get("recent_candidates"),
        settled_returns_pct=oos_stats.get("settled_returns"),
        equity_curve=oos_stats.get("equity_values"),
        as_of_date=as_of_date,
        model_cutoff_date=cutoff_date,
        recent_trigger_rate=oos_stats.get("recent_trigger_rate"),
        missing_feat_rate=missing_rate,
    )

    # --- 3. 构造选股清单与近阈值观察候选 ---
    picks_list: list[dict[str, Any]] = []
    near_list: list[dict[str, Any]] = []

    if len(scored):
        elig = scored[(scored["q180"] >= QROLL_THR) & (scored["t1_gap"] <= GAP_CAP_PCT)].copy()
        elig = elig.sort_values("rank_score", ascending=False).head(TOP_K)
        slot_alloc = round(BASE_SLOT_PCT * health["size_mult"], 1)

        for rank_i, (_, r) in enumerate(elig.iterrows(), 1):
            o1 = float(r["o1"]) if pd.notna(r.get("o1")) else None
            limit_px = round_cent(o1 * LIMIT_CHASE_MULT) if o1 else None
            hist_mean = oos_stats.get("mean_ret", 1.64)
            exp_ret = round(float(hist_mean * (0.85 + 0.30 * float(r["q180"]))), 2)
            picks_list.append({
                "rank": rank_i,
                "code": str(r["代码"]).zfill(6),
                "name": str(r.get("名称", ""))[:8],
                "open_price": round(o1, 2) if o1 else None,
                "limit_buy_price": limit_px,
                "t1_gap_pct": round(float(r["t1_gap"]), 2),
                "t_pct_chg": round(float(r.get("f_pct_chg", 0.0)) * 100.0, 2),
                "q180_pct": round(float(r["q180"]) * 100.0, 1),
                "p_win1_pct": round(float(r.get("p_win1_cal", 0.5)) * 100.0, 1),
                "rank_score": round(float(r["rank_score"]), 3),
                "slot_alloc_pct": slot_alloc,
                "expected_ret_pct": exp_ret,
                "actual_ret_pct": round(float(r["net_p30_trail"]), 2) if ("net_p30_trail" in r and pd.notna(r["net_p30_trail"]) and mode != "live") else None,
                "action": "建议挂单(09:26-09:29)" if health["can_trade"] else "熔断禁止下单",
                "blocked_by_health": not health["can_trade"],
                "exit_rule": "T+1/T+2 09:35封板留至收盘(连板延至T+3开盘)，否则T+2 09:30-10:00均价卖",
            })

        picked_codes = {x["code"] for x in picks_list}
        rest = scored[~scored["代码"].isin(picked_codes)].sort_values("s_master", ascending=False).head(6)
        for _, r in rest.iterrows():
            gap_v = float(r["t1_gap"])
            q_v = float(r["q180"])
            if q_v < QROLL_THR:
                why = f"分位 {q_v*100:.1f}% < 95%"
            elif gap_v > GAP_CAP_PCT:
                why = f"开盘 {gap_v:+.2f}% > -2.0%"
            else:
                why = "超出当日 Top2 槽位上限"
            near_list.append({
                "code": str(r["代码"]).zfill(6),
                "name": str(r.get("名称", ""))[:8],
                "t1_gap_pct": round(gap_v, 2),
                "q180_pct": round(q_v * 100.0, 1),
                "rank_score": round(float(r["rank_score"]), 3),
                "filter_reason": why,
            })

    avg_exp = round(float(np.mean([p["expected_ret_pct"] for p in picks_list])), 2) if picks_list else 0.0
    payload = {
        "generated_at": now_str,
        "elapsed_sec": round(time.time() - t0, 2),
        "mode": mode,
        "mode_label": mode_label,
        "is_live": mode == "live",
        "data_day": data_day,
        "target_day": target_day,
        "model_version": bundle["version"] if bundle else "v2.0_2slot25",
        "model_cutoff": cutoff_date,
        "tracking": {
            "latest_scored_date": oos_stats.get("latest_oos_date", ""),
            "latest_settled_date": oos_stats.get("latest_settled_date", ""),
            "latest_exit_date": oos_stats.get("latest_exit_date", ""),
            "n_live_days": oos_stats.get("n_live_days", 0),
        },
        "sizing": {
            "max_slots": MAX_SLOTS,
            "base_slot_pct": BASE_SLOT_PCT,
            "effective_slot_pct": round(BASE_SLOT_PCT * health["size_mult"], 1),
            "max_total_pct": round(MAX_TOTAL_PCT * health["size_mult"], 1),
        },
        "health": health,
        "health_text": render_health_report(health),
        "n_candidates_scored": int(len(scored)),
        "picks": picks_list,
        "near_miss": near_list,
        "today_expected_ret_pct": avg_exp,
        "warnings": warnings_list,
        "oos_metrics": {
            k: v for k, v in oos_stats.items()
            if k in ("n_trades", "win_rate", "mean_ret", "median_ret", "cagr", "mdd", "sharpe", "calmar", "final_eq", "sparkline")
        },
    }
    if save_signal:
        SIGNAL_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
