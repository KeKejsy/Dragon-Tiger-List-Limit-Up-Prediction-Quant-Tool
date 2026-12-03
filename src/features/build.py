"""特征表组装：龙虎榜特征 + 量价特征 → 一张宽表。

设计原则
1. 特征清单集中在这里（FEATURE_GROUPS），模型层 import 它，不要在别处硬编码列名。
2. 日线是可选的。没有日线时只输出龙虎榜特征，流程不阻塞。
3. 组装完自动做缺失率体检，缺得太多的特征要显式报出来，不静默填 0。
"""
import numpy as np
import pandas as pd

from src.features.lhb import (
    HISTORY_FEATURES, LHB_FEATURES, MARKET_FEATURES, ROW_FEATURES, SECTION_FEATURES,
    CN_CODE, CN_DATE, build_lhb_features,
)
from src.features.price import (
    OPTIONAL_PRICE_FEATURES, PRICE_FEATURES, build_price_features,
)
from src.features.seal import SEAL_FEATURES

FEATURE_GROUPS: dict[str, list[str]] = {
    "龙虎榜资金": ROW_FEATURES,
    "截面": SECTION_FEATURES,
    "市场情绪": MARKET_FEATURES,
    "历史股性": HISTORY_FEATURES,
    "量价": PRICE_FEATURES,
    "封板": SEAL_FEATURES,
}
ALL_FEATURES: list[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]

# 训练时剔除的特征（2026-12-03 重训，施工单 P1-15 / F-2 + 阶段一共线清理）。
# 只是不进模型，列还留在表里 —— 下游对账、复核与注册表计数单测还要用。
#   f_is_st               常量（全 0），且与原始 is_st 完全重复
#   p_is_new_listed       常量（主板样本里没有次新）
#   f_mkt_n_lhb           ≡ f_peer_n（同日全池只数）
#   f_mkt_n_core          ≡ f_core_n（当日核心池只数）
#   s_n_bars              补齐分钟线后仍 61,842 个 48 + 1 个 47，零方差
#   s_close_dist_to_limit ≡ p_dist_to_limit（r = 1.0000）
#   s_first_idx           ≡ s_first_minute / 5 - 1（r = 1.0000）
#   s_seal_secs           ≡ s_seal_ratio * 14400（r = 1.0000）
#   p_turnover            ≈ f_turnover（r = 0.9999，且日线版有 2.0% 缺失、龙虎榜版 0 缺失）
DROPPED_FEATURES: set[str] = {
    "f_is_st", "p_is_new_listed", "f_mkt_n_lhb", "f_mkt_n_core", "s_n_bars",
    "s_close_dist_to_limit", "s_first_idx", "s_seal_secs", "p_turnover",
}


def build_feature_table(
    lhb: pd.DataFrame,
    daily_map: dict[str, pd.DataFrame] | None = None,
    is_st: bool = False,
) -> pd.DataFrame:
    """组装特征表。

    参数
        lhb:       主板龙虎榜明细（原始接口字段）
        daily_map: {6位代码: 日线DataFrame}。为 None 时只输出龙虎榜特征
        is_st:     是否 ST。ST 状态会变，跨年建议分段调用
    返回
        每行一个 (code, date)，含 f_* / p_* 特征与标签需要的原始字段
    """
    feat = build_lhb_features(lhb)

    if daily_map:
        price_frames = []
        for code, daily in daily_map.items():
            try:
                pf = build_price_features(daily, code, is_st=is_st)
            except ValueError:
                continue
            pf[CN_CODE] = code
            pf[CN_DATE] = pd.to_datetime(pf["date"])
            keep = [CN_CODE, CN_DATE] + [c for c in PRICE_FEATURES + OPTIONAL_PRICE_FEATURES
                                        if c in pf.columns]
            price_frames.append(pf[keep])
        if price_frames:
            price_all = pd.concat(price_frames, ignore_index=True)
            feat = feat.merge(price_all, on=[CN_CODE, CN_DATE], how="left")

    feat["in_core_pool"] = feat["pool"].isin(["single", "three_day"]).astype(int)
    return feat


def available_features(df: pd.DataFrame) -> list[str]:
    """当前表里实际存在的特征列（保持注册表顺序，剔除 DROPPED_FEATURES）。"""
    return [c for c in ALL_FEATURES + OPTIONAL_PRICE_FEATURES
            if c in df.columns and c not in DROPPED_FEATURES]


def feature_report(df: pd.DataFrame, top: int = 40) -> pd.DataFrame:
    """缺失率体检。缺失率 >50% 的特征在训练前必须做决定：填值、删列或加缺失标记。"""
    rows = []
    group_of = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}
    for c in available_features(df)[:top]:
        s = df[c]
        rows.append({
            "特征": c,
            "组": group_of.get(c, "可选"),
            "缺失率": round(float(s.isna().mean()), 4),
            "非空数": int(s.notna().sum()),
            "均值": round(float(s.mean()), 4) if s.notna().any() else np.nan,
            "标准差": round(float(s.std()), 4) if s.notna().sum() > 1 else np.nan,
        })
    return pd.DataFrame(rows).sort_values("缺失率", ascending=False).reset_index(drop=True)


def lookahead_audit(
    lhb: pd.DataFrame,
    cutoff: str,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """截断法未来函数审计。

    做法：用全量数据算一遍特征，再用 cutoff 之前的数据算一遍，
    对齐同一行 (code, cutoff) 比较。若某个特征在两次结果里不同，
    说明它用到了 cutoff 之后的信息。

    返回
        不一致的特征清单（空表 = 通过）
    """
    features = features or LHB_FEATURES
    cutoff = pd.Timestamp(cutoff)

    full = build_lhb_features(lhb)
    trunc = build_lhb_features(lhb[pd.to_datetime(lhb[CN_DATE]) <= cutoff])

    a = full[(full[CN_DATE] == cutoff)].set_index(CN_CODE)
    b = trunc[(trunc[CN_DATE] == cutoff)].set_index(CN_CODE)
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return pd.DataFrame([{"code": "*", "特征": "*", "说明": "cutoff 当日无数据，换个日期"}])

    bad = []
    for c in features:
        if c not in a.columns or c not in b.columns:
            continue
        x, y = a.loc[common, c], b.loc[common, c]
        diff = ~((x - y).abs() <= 1e-9) & ~(x.isna() & y.isna())
        if diff.any():
            bad.append({"特征": c, "不一致行数": int(diff.sum()), "样例": x[diff].head(3).tolist()})
    return pd.DataFrame(bad)
