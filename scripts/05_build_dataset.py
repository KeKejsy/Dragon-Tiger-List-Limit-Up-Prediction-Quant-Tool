"""Step 5: 组装训练数据集 —— 龙虎榜特征 + 量价特征 + 标签。

输入
  data/processed/features_lhb.parquet     龙虎榜特征（Step 3）
  data/raw/daily/{code}.parquet           日线（Step 4）

输出
  data/processed/dataset_v1.parquet       一行一个 (code, 上榜日)，含特征与标签
  data/processed/dataset_v1_report.txt    过滤漏斗 + 标签分布 + 真实 baseline

样本过滤（顺序即漏斗）
  1. 核心池：单日涨幅榜 + 三日涨幅榜
  2. 剔除 ST/*ST
  3. 剔除上市未满 20 个交易日（p_is_new_listed）
  4. 剔除标签无效（停牌、T+1 不存在、无涨跌幅限制期）

标签口径见 src/labels/builder.py：主标签 y_limit / y_limit_tradable，
辅助 y_5pct / y_open_profit，另有 gap / intraday / ret_t1 供收益分解。
"""
import sys
from pathlib import Path

import numpy as np
import argparse

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.build import FEATURE_GROUPS, available_features  # noqa: E402
from src.features.price import OPTIONAL_PRICE_FEATURES, PRICE_FEATURES, build_price_features  # noqa: E402
from src.labels.builder import build_labels, label_summary  # noqa: E402

PROC = ROOT / "data" / "processed"
DAILY = ROOT / "data" / "raw" / "daily"
OUT_PARQUET = PROC / "dataset_v1.parquet"
OUT_REPORT = PROC / "dataset_v1_report.txt"
PENDING = PROC / "pending_latest.parquet"   # 标签待定（T+1 未发生）的最新上榜日

LABEL_COLS = ["y_limit", "y_limit_tradable", "y_5pct", "y_open_profit",
              "gap", "intraday", "ret_t1", "valid", "lp_next", "next_date"]


def attach_code_features(feat: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    """逐只股票拼上标签与量价特征。"""
    parts, missing, failed = [], [], []
    codes = sorted(feat["代码"].unique())

    for i, code in enumerate(codes, 1):
        fp = DAILY / f"{code}.parquet"
        if not fp.exists():
            missing.append(code)
            continue
        try:
            daily = pd.read_parquet(fp)
            lab = build_labels(daily, code, is_st=False)
            pf = build_price_features(daily, code, is_st=False)
        except Exception as e:                      # 单票异常不该拖垮整体
            failed.append(f"{code}:{type(e).__name__}")
            continue

        keep_p = ["date"] + [c for c in PRICE_FEATURES + OPTIONAL_PRICE_FEATURES if c in pf.columns]
        merged = (
            feat[feat["代码"] == code]
            .merge(lab[["date"] + LABEL_COLS], left_on="上榜日", right_on="date", how="left")
            .merge(pf[keep_p], on="date", how="left")
        )
        parts.append(merged)

        if i % 500 == 0:
            log.append(f"    已处理 {i}/{len(codes)} 只")

    log.append(f"  日线缺失 {len(missing)} 只 | 处理失败 {len(failed)} 只")
    if failed:
        log.append(f"  失败样例: {failed[:5]}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description="组装训练数据集")
    ap.add_argument("--core-only", action="store_true",
                    help="只保留核心池（单日涨幅榜+三日涨幅榜），Step 9 之前的旧口径")
    args = ap.parse_args()

    log: list[str] = []
    log.append("=== Step 5: 组装数据集 ===")

    feat = pd.read_parquet(PROC / "features_lhb.parquet")
    log.append(f"输入龙虎榜特征 {len(feat):,} 行")
    if args.core_only:
        feat = feat[feat["in_core_pool"] == 1].copy()
        log.append(f"核心池（单日榜+三日榜） {len(feat):,} 行")
    else:
        # 默认全池。Step 21 实测：全池 Top10 涨停率 37.9% > 核心池 33.9%，
        # 且日均候选 38 只 > 18 只。把"明显不会涨停"的票放进来当陪衬，
        # 模型反而更容易挑出真票 —— 之前锁死在涨幅榜是过度保守。
        log.append(f"全池（所有上榜单，含换手率/振幅/跌幅榜） {len(feat):,} 行")
    if feat["上榜日"].dtype == object:
        feat["上榜日"] = pd.to_datetime(feat["上榜日"])

    df = attach_code_features(feat, log)
    if df.empty:
        log.append("没有拼出任何数据，检查日线是否已回填")
        OUT_REPORT.write_text("\n".join(log), encoding="utf-8")
        return

    # 封板特征（5 分钟线，Step 10 产出）。没有就跳过，不阻塞主流程
    seal_path = PROC / "seal_features.parquet"
    if seal_path.exists():
        seal = pd.read_parquet(seal_path)
        seal["上榜日"] = pd.to_datetime(seal["date"])
        seal = seal.drop(columns=["date"]).rename(columns={"code": "代码"})
        before = len(df)
        df = df.merge(seal, on=["代码", "上榜日"], how="left")
        hit = df["s_is_zt"].notna().mean() if "s_is_zt" in df else 0
        log.append(f"并入封板特征：{before:,} 行，命中率 {hit*100:.1f}%")
    else:
        log.append("未找到 seal_features.parquet，跳过封板特征")

    # 过滤漏斗
    funnel = [("核心池" if args.core_only else "全池", len(df))]
    df = df[df["f_is_st"] == 0]
    funnel.append(("剔除 ST", len(df)))
    df = df[df.get("p_is_new_listed", 0) != 1]
    funnel.append(("剔除上市<20交易日", len(df)))

    # 制度断点（施工单 F-3 / P2-18）：2020-08-24 创业板注册制首批上市，
    # 涨跌幅 10% -> 20%，情绪分流导致主板连板高度下台阶。
    # data/meta/regime_events.csv 明确标注「2020-08 前后样本不可混训」，
    # 而训练的起始一直是 2020-01-02。首折测试是 2023 年，训练集混了这 8 个月。
    df = df[df["上榜日"] >= "2020-08-24"]
    funnel.append(("剔除 2020-08-24 前（制度断点）", len(df)))

    # --- 标签待定样本 ---
    # next_date 为空 ⟺ 该股日线的最后一行 ⟺ T+1 还没发生。这不是脏数据，
    # 就是"今天盘后要预测的这批"，必须单独存下来，否则被下面的 valid 过滤吃掉。
    latest = df["上榜日"].max()
    pend = df[(df["上榜日"] >= latest - pd.Timedelta(days=3))
              & (df["next_date"].isna()) & (df["date"].notna())].copy()
    if len(pend):
        pend.to_parquet(PENDING, index=False)
        log.append(f"\n待预测样本 {len(pend)} 行（{pend['上榜日'].max().date()}）"
                   f"→ {PENDING.name}")

    df = df[df["valid"] == 1]
    funnel.append(("剔除标签无效(停牌/缺T+1)", len(df)))

    log.append("\n过滤漏斗：")
    prev = None
    for name, n in funnel:
        drop = "" if prev is None else f"  (-{prev - n:,})"
        log.append(f"  {name:<24} {n:>7,}{drop}")
        prev = n

    log.append("\n标签分布：")
    for k, v in label_summary(df).items():
        log.append(f"  {k}: {v}")

    # 真实 baseline（真标签，不再是代理口径）
    log.append("\n=== Baseline（每日 Top3，真标签 y_limit）===")
    log.append(baseline(df).to_string(index=False))
    log.append("\n=== Baseline（可成交标签 y_limit_tradable）===")
    log.append(baseline(df, label="y_limit_tradable").to_string(index=False))

    df.to_parquet(OUT_PARQUET, index=False)
    log.append(f"\n写入 {OUT_PARQUET}  ({len(df):,} 行 x {len(df.columns)} 列)")
    feats = available_features(df)
    log.append(f"可用特征 {len(feats)} 个：{[k for k, v in FEATURE_GROUPS.items()]}")

    text = "\n".join(log)
    print(text)
    OUT_REPORT.write_text(text, encoding="utf-8")


def baseline(df: pd.DataFrame, top_n: int = 3, label: str = "y_limit") -> pd.DataFrame:
    d = df[df[label].notna()].copy()
    d["hit"] = d[label].astype(float)
    d["ret"] = d["ret_t1"]
    rules = {
        "B0 随机": None,
        "B1 净买入额": "f_net_buy_yi",
        "B2 净买入占成交比": "f_net_buy_ratio",
        "B3 净买入占流通市值": "f_net_buy_to_cap",
        "B4 当日涨幅": "f_pct_chg",
        "B5 历史涨停率": "f_hist_limit_rate",
    }
    rows = []
    rng = np.random.default_rng(42)
    for name, col in rules.items():
        picks = []
        for _, g in d.groupby("上榜日"):
            if col is None:
                picks.append(g.sample(n=min(top_n, len(g)), random_state=int(rng.integers(1e9))))
            elif col in g.columns:
                picks.append(g.nlargest(top_n, col))
        if not picks:
            continue
        p = pd.concat(picks)
        rows.append({
            "策略": name, "样本": len(p),
            "命中率": round(p["hit"].mean() * 100, 2),
            "次日均涨": round(p["ret"].mean(), 2),
            "次日中位": round(p["ret"].median(), 2),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
