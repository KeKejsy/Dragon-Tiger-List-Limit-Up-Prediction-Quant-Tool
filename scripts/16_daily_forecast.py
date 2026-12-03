"""每日预测输出：给出 T+1 的「收盘涨停」和「涨幅≥5%」概率，附操作意见。

设计原则（按用户要求）
    1. 预测目标是「T+1 会不会大涨」，**不考虑能不能买进**。
       买不进是执行问题，不该污染概率估计。
    2. 输出三个数：P(收盘涨停)、P(≥5%)、预期开盘跳空（判断高开还是低开）。
    3. 操作意见只作参考，且只用已验证过的规则，不编。

三个模型（同一套 74 个特征，同一套滚动切分）
    y_limit  收盘涨停        二分类
    y_5pct   收盘涨幅 ≥5%    LambdaRank（见下）
    gap      次日开盘跳空    回归（判断高开/低开）

为什么 ≥5% 那条腿换了排序目标（Step 18 的结论）
    二分类的 AUC 是**全样本**排序，而我们每天只在前 17 只里挑前 3 只，
    这是组内排序问题。换成 lambdarank（按日分组、相关度 0/1/2/3，
    truncation=5、leaves=15）后，样本外 Top1 的 ≥5% 命中率
    64.4% → 66.4%，NDCG@5 0.5948 → 0.6066，Top3 56.4% → 57.0%，
    Top3 涨停命中 49.3% → 50.6%，三个随机种子方向一致。
    差异不显著（Top1 的 95%CI [-0.1, +4.2]pp，p≈0.08），但方向和量级都稳定。

    也试过「0.7×排序分位 + 0.3×二分类分位」的混合：Top1 再高 0.4pp，但 w 的曲线
    不平滑（63.6/63.3/63.9/65.5/65.1），判断是噪声，因此不引入这个调参权重。
    纯 lambdarank 在 Top1、Top3、涨停命中、NDCG@5 上都不低于二分类，够简单也够用。

概率必须校准
    AUC 只说明排序好，不代表「预测 40% 就真的 40%」。脚本输出可靠性表，
    并用按年滚动 isotonic（只用当年之前的样本外预测拟合；排序分数用上一年，
    因为它的绝对位置会随模型版本平移）。
    校准拟合在**混合分数**上 —— 排序和概率必须出自同一个分数，
    否则会出现「按 A 排序、按 B 给概率」的自相矛盾。
    实测 Top1 平均预测 67.0% vs 实际 67.4%，保序性 0 违例。

用法
    ./.venv/Scripts/python.exe scripts/16_daily_forecast.py                 # 全量回测 + 校准表
    ./.venv/Scripts/python.exe scripts/16_daily_forecast.py --date 2026-11-25  # 输出该日预测表
    ./.venv/Scripts/python.exe scripts/16_daily_forecast.py --no-rank        # 退回纯二分类对比
"""
import argparse
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features.build import available_features  # noqa: E402
from src.models.calibrate import (calibrate_apply, calibrate_by_year,  # noqa: E402
                                  head_bias, monotonic_violations, reliability)
from src.models.rank import fit_ranker, seed_params, topk  # noqa: E402

DATA = "data/processed/dataset_v1.parquet"
PENDING = "data/processed/pending_latest.parquet"   # 标签待定：T+1 还没发生的那一天
OUT = Path("data/processed/forecast_oos.parquet")
REPORT = Path("data/processed/forecast_report.txt")


@lru_cache(maxsize=1)
def code_version() -> str:
    """当前代码的 git 短 hash —— 「这条预测是哪一版特征算出来的」。

    补跑与真落盘的唯一差别就是特征代码版本：截止日相同、都只用当日及以前的
    数据、模型也冻结。所以把版本记进存档，事后才能判断某批补跑有没有跨过
    特征修改，而不是靠回忆。

    工作区有未提交改动时加 ``+dirty`` —— 那种情况下 hash 已经不代表实际跑的代码。
    取不到 git（不是仓库 / 没装）就返回 unknown，不影响预测本身。
    """
    root = Path(__file__).resolve().parents[1]

    def _git(*args: str):
        return subprocess.run(["git", *args], cwd=root, capture_output=True,
                              text=True, timeout=5)

    try:
        r = _git("rev-parse", "--short", "HEAD")
        if r.returncode != 0 or not r.stdout.strip():
            return "unknown"
        ver = r.stdout.strip()
        # 只算已跟踪文件的改动，避免 data/ 那堆未跟踪的中间产物天天把状态刷成 dirty
        d = _git("status", "--porcelain", "--untracked-files=no")
        return f"{ver}+dirty" if (d.returncode == 0 and d.stdout.strip()) else ver
    except (OSError, subprocess.SubprocessError):
        return "unknown"

FOLDS = [
    ("2022-12-31", "2023-01-01", "2023-12-31"),
    ("2023-12-31", "2024-01-01", "2024-12-31"),
    ("2024-12-31", "2025-01-01", "2025-12-31"),
    ("2025-12-31", "2026-01-01", "2026-12-31"),
]
EMBARGO = 10
WEIGHT_3DAY = 0.4
ROUNDS = 400

# 排序臂：Step 18 网格里冠军（≥3 年不劣于二分类 + NDCG@5 最高）
RANK_OVER = seed_params({"lambdarank_truncation_level": 5, "num_leaves": 15})

PARAMS_CLS = dict(objective="binary", metric="auc", learning_rate=0.03,
                  num_leaves=31, min_data_in_leaf=60, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=5, lambda_l2=3.0,
                  verbose=-1, num_threads=4)
PARAMS_REG = dict(objective="regression", metric="rmse", learning_rate=0.03,
                  num_leaves=31, min_data_in_leaf=60, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=5, lambda_l2=3.0,
                  verbose=-1, num_threads=4)


def calib_windows(day) -> tuple[pd.Timestamp, int]:
    """实时预测用的校准窗口：(「本年之前」的起点, 「上一年」的年份)。

    写死成 2026-01-01 / 2025 的话，2027 年会继续用越来越旧的样本校准。
    改成跟着预测日走以后，2026 年的结果与硬编码**完全等价**
    （< 2026-01-01、== 2025），2027 年自动变成 < 2027-01-01、== 2026。
    """
    y = int(pd.Timestamp(day).year)
    return pd.Timestamp(f"{y}-01-01"), y - 1


def check_fold_coverage(df: pd.DataFrame, log: list) -> None:
    """数据超出滚动折覆盖范围时告警。

    **绝不自动加折。** 按数据年份动态生成 FOLDS 看着很聪明，实际会让 2027 年
    自动多出一折：`deploy` 从「训练截止 2025-12-31」静默换成「训练截止
    2026-12-31」的新模型，而存档、校准器、179 笔对账全都基于旧模型 ——
    等于不声不响换了个模型，还假装是同一件事。要加折就人工加，并且先说清楚。
    """
    if not len(df):
        return
    last = pd.Timestamp(FOLDS[-1][2])
    data_max = pd.Timestamp(df["上榜日"].max())
    if data_max <= last:
        return
    log.append(f"\n[!] 数据已超出验证折覆盖：末折到 {last.date()}，数据到 {data_max.date()}")
    log.append("    超出的样本不进 oos —— 回测曲线不再更新，复核口径（oos_stop_state）会失真。")
    log.append("    要覆盖新一年只能人工往 FOLDS 加一折，但那等于重训：")
    log.append("    deploy 会换成训练截止更新的模型，而存档和校准器还停在旧分布上。")
    log.append("    先确认是否真要动冻结模型，再改 FOLDS。")


def sample_weight(tr: pd.DataFrame) -> np.ndarray:
    return np.where(tr["f_is_3day"] == 1, WEIGHT_3DAY, 1.0)


def walk_forward(df: pd.DataFrame, feats: list[str], log: list,
                 use_rank: bool = True) -> tuple[pd.DataFrame, dict]:
    """全部目标一起滚动，返回 (样本外预测, 末折模型)。

    末折模型单独返回，专门用来预测「标签还没产生」的最新一天。
    必须用它而不是「拿全量数据重训一个」：末折模型训练截止 2025-12-31（含 embargo），
    与 2026 全年回测、与后面拟合的校准器是同一个模型版本。用全量重训会把分数分布
    平移，而校准器是在旧分布上拟合的，两者拼起来就是错的。
    """
    parts = []
    deploy: dict = {}
    dates_all = np.sort(df["上榜日"].unique())
    for k, (tr_end, te_s, te_e) in enumerate(FOLDS):
        before = dates_all[dates_all <= np.datetime64(tr_end)]
        cutoff = before[-EMBARGO] if len(before) > EMBARGO else np.datetime64(tr_end)
        tr = df[df["上榜日"] <= cutoff]
        te = df[(df["上榜日"] >= np.datetime64(te_s)) &
                (df["上榜日"] <= np.datetime64(te_e))].copy()
        if len(tr) < 800 or len(te) < 50:
            continue

        line = f"  {te_s[:4]}: 训练 {len(tr):>5} 测试 {len(te):>4}"

        # 涨停：二分类（Step 18 里排序目标在这一条上没有优势，不动）
        sub = tr[tr["y_limit"].notna()]
        m = lgb.train(seed_params(PARAMS_CLS), lgb.Dataset(sub[feats], label=sub["y_limit"],
                                              weight=sample_weight(sub)),
                      num_boost_round=ROUNDS)
        te["p_limit"] = m.predict(te[feats])
        auc = roc_auc_score(te["y_limit"], te["p_limit"]) if te["y_limit"].nunique() > 1 else np.nan
        line += f" | AUC_limit {auc:.4f}"

        # ≥5%：二分类 + lambdarank 混合
        sub5 = tr[tr["y_5pct"].notna()]
        m5 = lgb.train(seed_params(PARAMS_CLS), lgb.Dataset(sub5[feats], label=sub5["y_5pct"],
                                               weight=sample_weight(sub5)),
                       num_boost_round=ROUNDS)
        te["p_5pct_bin"] = m5.predict(te[feats])
        if use_rank:
            mr, _, _ = fit_ranker(tr, feats, "graded", rounds=ROUNDS, params_over=RANK_OVER)
            te["s_rank5"] = mr.predict(te[feats])
            te["s_5pct"] = te["s_rank5"]
        else:
            te["s_5pct"] = te["p_5pct_bin"]
        auc5 = roc_auc_score(te["y_5pct"], te["s_5pct"]) if te["y_5pct"].nunique() > 1 else np.nan
        line += f" | AUC_5pct {auc5:.4f}"

        # 隔夜跳空：回归
        sub = tr[tr["gap"].notna()]
        mg = lgb.train(seed_params(PARAMS_REG), lgb.Dataset(sub[feats], label=sub["gap"],
                                               weight=sample_weight(sub)),
                       num_boost_round=ROUNDS)
        te["pred_gap"] = mg.predict(te[feats])
        line += f" | MAE_gap {float(np.abs(te['pred_gap'] - te['gap']).mean()):.2f}"
        log.append(line)
        parts.append(te)

        if k == len(FOLDS) - 1:
            deploy = {"limit": m, "5pct_bin": m5,
                      "rank": mr if use_rank else None, "gap": mg,
                      "cutoff": str(cutoff)[:10], "n_train": len(tr)}

    oos = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return oos, deploy


def predict_pending(pend: pd.DataFrame, deploy: dict, feats: list[str]) -> pd.DataFrame:
    """用末折模型给待预测样本打分。只做打分，不做校准（校准要用 oos 拟合）。"""
    out = pend.copy()
    out["p_limit"] = deploy["limit"].predict(out[feats])
    out["p_5pct_bin"] = deploy["5pct_bin"].predict(out[feats])
    out["s_5pct"] = (deploy["rank"].predict(out[feats]) if deploy.get("rank") is not None
                     else out["p_5pct_bin"])
    out["pred_gap"] = deploy["gap"].predict(out[feats])
    return out


def advice(row) -> str:
    """这一行的客观状态描述。**只描述，不给买卖建议。**

    买不买由 23_track_live.py 的 F 段统一判（P≥60% + 预期低开 + 开盘≤3%）。
    这里再给一套建议，就会和 F 段打架 —— 历史上真的打错过：
    这里的触发价算的是 `收盘 × 0.97`（低开才买），F 段算的是 `× 1.03`（涨了也能买），
    方向相反，同一晚上两份报告，看哪份都可能买错。

    封板判定必须用 p_is_zt（日线口径 = 收盘是否在涨停价），不能用 s_is_zt。
    s_is_zt 的真实含义是「盘中曾封住」——实测有 987 条（3.3%）是炸板，
    s_is_zt=1 但收盘没封住。用 s_is_zt 会把这些票说成「T日封板」，直接误导下单。
    """
    parts = []
    sealed = row.get("p_is_zt") == 1
    gap = row.get("pred_gap", np.nan)

    if sealed:
        parts.append("T日封板")
    elif row.get("s_is_zt") == 1:
        parts.append("T日炸板未封")          # 盘中封过、收盘掉下来，性质完全不同
    else:
        parts.append("T日未封板")

    if pd.notna(gap):
        if gap >= 5:
            parts.append("预期大幅高开，难成交")
        elif gap >= 2:
            parts.append("预期高开")
        elif gap >= -1:
            parts.append("预期平开")
        else:
            parts.append(f"预期低开{gap:.1f}%")
    return " · ".join(parts)


def render_day(day_all: pd.DataFrame, header: str, log: list[str], top: int = 15) -> None:
    """打印一个交易日的预测表，按 ≥5% 排序分取前 top 只。

    **这张表只回答「模型怎么看这一天」，不出买点。**

    买点要同时满足 P≥60% + 预期低开，还得算挂单价和撤单规则，统一由
    `23_track_live.py` 的 F 段输出。以前这里也有一张【低开候选】，
    用的是旧规则（触发价 `收盘 × 0.97`，即低开 3% 才买），和 F 段的
    `收盘 × 1.03` 方向相反 —— 同一晚上两份报告给出相反的操作，已删除。
    """
    day = day_all.sort_values("s_5pct", ascending=False).head(top)
    log.append(f"\n\n{'='*74}")
    log.append(f"  {header}")
    log.append(f"{'='*74}")
    log.append(f"{'代码':<8}{'名称':<9}{'P(涨停)':>8}{'P(≥5%)':>8}{'预期开盘':>9}"
               f"{'T日涨幅':>9}  状态")
    log.append("-" * 74)
    for _, r in day.iterrows():
        nm = str(r.get("名称", ""))[:7]
        log.append(
            f"{r['代码']:<8}{nm:<9}"
            f"{r['p_limit_cal']*100:>7.0f}%{r['p_5pct_cal']*100:>7.0f}%"
            f"{r['pred_gap']:>+8.1f}%{r['f_pct_chg']*100:>+8.1f}%  "
            f"{advice(r)}")
    log.append("-" * 74)
    log.append("按 5% 分数降序。概率已校准，可直接当频率理解。")
    log.append("「预期开盘」是回归点估计，误差约 3pp，只用来看方向。")
    log.append("")
    log.append("买点清单不在这张表里。跑 scripts/23_track_live.py，看输出的")
    log.append("「=== F 明日操作 ===」段 —— 那里给的是该挂哪几只、挂单价多少、什么时候撤单。")


def forecast_latest(oos: pd.DataFrame, deploy: dict, feats: list[str],
                    top: int, core_only: bool = False,
                    pend_df: pd.DataFrame | None = None,
                    backfilled: int = 0, quiet: bool = False) -> list[str]:
    """预测「T+1 还没发生」的最新上榜日，并把预测存档。

    校准口径与回测严格一致：
      P(涨停) 二分类 → 用 2026 年之前全部样本外预测拟合 isotonic
      P(≥5%)  排序分 → 只用 2025 年（上一年）拟合，因为它随模型版本平移

    pend_df / backfilled / quiet 是给「补跑」用的：传一个指定日期的样本进来，
    就能把那天漏掉的预测按同一套口径重算并存档。
    """
    log: list[str] = []
    if pend_df is not None:
        pend = pend_df.copy()
        if core_only and "in_core_pool" in pend.columns:
            pend = pend[pend["in_core_pool"] == 1]
        if not len(pend):
            return log
        pend["上榜日"] = pd.to_datetime(pend["上榜日"])
        day = pend["上榜日"].max()
        got = predict_pending(pend, deploy, feats)
        return _finish_forecast(got, oos, deploy, top, log, day,
                                core_only, backfilled, quiet)

    fp = Path(PENDING)
    if not fp.exists():
        return log
    pend = pd.read_parquet(fp)
    if core_only and "in_core_pool" in pend.columns:
        pend = pend[pend["in_core_pool"] == 1]
    if not len(pend):
        return log
    pend["上榜日"] = pd.to_datetime(pend["上榜日"])
    day = pend["上榜日"].max()
    got = predict_pending(pend, deploy, feats)
    return _finish_forecast(got, oos, deploy, top, log, day,
                            core_only, backfilled, quiet)


# 极端日判据：真正未涨停的非核心池票中位分数 vs 严格历史滚动中位
EXTREME_MULT = 3.0
EXTREME_MIN_NONCORE = 10       # 未涨停非核心池少于这么多只时中位不稳，不据此判
EXTREME_LOOKBACK_DAYS = 250    # 滚动历史窗口（交易日），严格只用 < day 的历史数据


def _unsealed_noncore_mask(df: pd.DataFrame) -> pd.Series:
    """真正未封板的非核心池样本：既不在涨幅偏离核心池，当日收盘也未涨停。

    大盘暴涨（>3%）日，个股 +10% 涨停相对指数偏离不足 7%，若因换手/振幅上榜
    会落入 in_core_pool==0（如 2024-10-25 实际次日涨停率 80%）。把这类真涨停股
    当成「非核心弱票外推」去拦，会导致极端日判据在牛市大涨日方向反相。
    """
    mask = df["in_core_pool"] == 0
    if "p_is_zt" in df.columns:
        mask = mask & (df["p_is_zt"].fillna(0) == 0)
    return mask


def noncore_base_median(oos: pd.DataFrame) -> pd.Series:
    """按年统计「未涨停非核心池」票的样本外 p_limit 中位（供年度分布核查）。"""
    nc = oos[_unsealed_noncore_mask(oos)]
    if not len(nc):
        return pd.Series(dtype=float)
    return nc.groupby(nc["上榜日"].dt.year)["p_limit"].median()


def extreme_reference(oos: pd.DataFrame, day) -> float:
    """预测日对应的严格历史基准中位：只取 < day 最近 250 个交易日的未涨停非核心池样本。

    消除按自然年全量聚合带来的年内前视偏差（年初预测绝不偷看年末分数分布），
    同时跨年平滑衔接。
    """
    ts = pd.Timestamp(day)
    nc = oos[(oos["上榜日"] < ts) & _unsealed_noncore_mask(oos)]
    if not len(nc):
        return float("nan")
    recent_days = np.sort(nc["上榜日"].unique())[-EXTREME_LOOKBACK_DAYS:]
    sub = nc[nc["上榜日"].isin(recent_days)]
    return float(sub["p_limit"].median()) if len(sub) else float("nan")


def mark_extreme_days(oos: pd.DataFrame) -> pd.DataFrame:
    """给每个交易日打「极端日」标记，口径与 _finish_forecast 里的自检完全一致。

    规则（严格因果，无年内前视）：
        当日总候选不足 10 只，或**未涨停非核心池**那批票的预测中位超过 `< 当日`
        最近 250 个交易日同类样本历史中位的 3 倍。
    """
    d = oos.copy()
    if not len(d):
        d["extreme"] = pd.Series(dtype=int)
        return d
    nc = d[_unsealed_noncore_mask(d)]
    g = d.groupby("上榜日").size().rename("n_all").to_frame().sort_index()
    g = g.join(nc.groupby("上榜日")["p_limit"].agg(n_nc="size", nc_med="median"))
    g["n_nc"] = g["n_nc"].fillna(0)

    nc_by_day = {dt: grp["p_limit"].to_numpy(dtype=float) for dt, grp in nc.groupby("上榜日")}
    nc_days = sorted(nc_by_day)
    refs = []
    for day in g.index:
        idx = int(np.searchsorted(nc_days, day, side="left"))
        if idx == 0:
            refs.append(np.nan)
        else:
            win_days = nc_days[max(0, idx - EXTREME_LOOKBACK_DAYS):idx]
            arr = np.concatenate([nc_by_day[x] for x in win_days])
            refs.append(float(np.nanmedian(arr)) if len(arr) else np.nan)
    thr = pd.Series(refs, index=g.index) * EXTREME_MULT
    thin = g["n_all"] < 10
    hot = (g["n_nc"] >= EXTREME_MIN_NONCORE) & thr.notna() & (g["nc_med"] > thr)
    flag = (thin | hot).fillna(False)
    d["extreme"] = d["上榜日"].isin(set(g.index[flag])).astype(int)
    return d


def _finish_forecast(got: pd.DataFrame, oos: pd.DataFrame, deploy: dict,
                     top: int, log: list[str], day,
                     core_only: bool, backfilled: int, quiet: bool) -> list[str]:
    """极端日自检 → 校准 → 渲染 → 存档。实时预测和事后补跑共用这一段，
    保证两条路径的概率口径完全一致。"""

    # ---- 极端日自检 ----
    extreme = False
    if "in_core_pool" in got.columns:
        n_all = len(got)
        keep_mask = (got["in_core_pool"] == 1) | (
            got["p_is_zt"].fillna(0) == 1 if "p_is_zt" in got.columns else False
        )
        n_core = int(keep_mask.sum())
        nc = got[_unsealed_noncore_mask(got)]
        why = []
        if n_all < 10:
            why.append(f"候选仅 {n_all} 只（平时日均 30+）")
        if len(nc) >= EXTREME_MIN_NONCORE:
            base_med = extreme_reference(oos, day)
            nc_med = float(nc["p_limit"].median())
            if base_med == base_med and base_med > 0 and nc_med > EXTREME_MULT * base_med:
                why.append(f"未涨停非核心池 {len(nc)} 只的预测中位 {nc_med * 100:.1f}%，"
                           f"是这类票历史滚动中位 {base_med * 100:.1f}% 的 "
                           f"{nc_med / base_med:.1f} 倍")
        if why:
            log.append("\n[!] 极端日自检触发：" + "；".join(why))
            if 0 < n_core < n_all:
                log.append(f"    已自动回退到核心池/当日涨停股：{n_all} 只 -> {n_core} 只"
                           "（全池输出在这天不可信）")
                log.append("    注：下面的概率仍由全池模型给出，绝对值可能偏高几个点；"
                           "要精确值请用 --core-only 重跑（核心池模型）")
                got = got[keep_mask].copy()
                extreme = True
            elif n_core == 0:
                log.append("    当天核心池为空，无法回退 —— 下面的数字不可用于决策")
            else:
                log.append("    候选全部属于核心池，照常输出，概率仍请谨慎")

    # 校准窗口跟着预测日走，不写死年份（对 2026 年与原来的硬编码完全等价）。
    lim_start, prev_y = calib_windows(day)
    y = lim_start.year
    hist_lim = oos[oos["上榜日"] < lim_start]
    got["p_limit_cal"], ok_lim = calibrate_apply(hist_lim, "p_limit", "y_limit",
                                                 got["p_limit"])
    hist5 = oos[oos["上榜日"].dt.year == prev_y]
    if not len(hist5):
        hist5 = hist_lim
    got["p_5pct_cal"], ok5 = calibrate_apply(hist5, "s_5pct", "y_5pct", got["s_5pct"])
    if not ok5:
        got["p_5pct_cal"] = got["p_5pct_bin"]

    nxt = (day + pd.tseries.offsets.BDay(1)).date()
    scope = "核心池 · 极端日自动回退" if extreme else "全部上榜股"
    if quiet:
        log.append(f"  {day.date()} 候选 {len(got)} 只 · {scope} · "
                   f"Top1 预测 {got.sort_values('s_5pct', ascending=False)['p_limit_cal'].iloc[0]*100:.0f}%")
    else:
        log.append(f"\n\n{'#'*74}")
        log.append(f"#  最新盘后预测  {day.date()} 龙虎榜 → 下一交易日 {nxt}")
        log.append(f"#  模型：末折（训练截止 {deploy['cutoff']}，{deploy['n_train']:,} 条），"
                   f"与 2026 全年回测同一口径")
        log.append(f"#  候选 {len(got)} 只 · {scope}（已剔 ST / 次新）")
        log.append(f"#  校准：P(涨停) 用 {y} 前样本外拟合，P(≥5%) 用 {y - 1} 年拟合"
                   f"（{'均已校准' if ok_lim and ok5 else '部分未校准，已标注'}）")
        log.append(f"{'#'*74}")
        render_day(got, f"{day.date()} 盘后预测 · T+1 交易日 {nxt}", log, top)

    # 存档：这是唯一事后补不回来的东西（模型衰减只能靠它判断）
    # 必须存「排序分数」和「当日口径」，否则事后验证复现不了生产排序，
    # 也分不清哪些天是极端日回退、哪些是正常全池 —— 混在一起算命中率会失真。
    #
    # gap / ret_t1 是 T+1 的实际结果，真落盘当天拿不到（那时还没开盘），
    # 补跑时数据集里已经有值，顺手带上；真落盘的那些由 23_track_live 事后回填。
    # 存进去以后，对账不必每次都跟 dataset 再 merge 一遍。
    keep = [c for c in ("代码", "名称", "上榜日", "收盘价", "f_pct_chg", "p_zt_streak",
                        "s_is_zt", "p_is_zt", "s_seal_ratio", "s_5pct",
                        "p_limit_cal", "p_5pct_cal", "pred_gap",
                        "in_core_pool", "gap", "ret_t1") if c in got.columns]
    rec = got[keep].copy()
    rec["rank"] = rec["s_5pct"].rank(ascending=False, method="first").astype(int)
    rec["n_candidates"] = len(rec)
    rec["extreme"] = int(extreme)
    rec["pool_mode"] = "core_only" if core_only else ("auto_fallback" if extreme else "full")
    rec["生成时间"] = pd.Timestamp.now().floor("s")
    rec["训练截止"] = deploy["cutoff"]
    # 记下特征代码版本：补跑与真落盘唯一的差别就在这里，不记就只能靠回忆。
    rec["代码版本"] = code_version()
    rec["backfilled"] = int(backfilled)
    hist_fp = Path("data/processed/forecast_history.parquet")
    if hist_fp.exists():
        old = pd.read_parquet(hist_fp)
        # 同一天整批替换，不能只按 (代码, 上榜日) 去重：
        # 极端日回退会改变候选集合，去重只会覆盖重叠的那几只，上一次多出来的
        # 股票会留在存档里，算命中率时混进不该出现的样本（2026-11-27 实测：
        # 25 行旧口径 + 4 行回退后的记录并存，被当成 29 只候选）。
        old = old[pd.to_datetime(old["上榜日"]).dt.normalize() != pd.Timestamp(day).normalize()]
        allr = pd.concat([old, rec], ignore_index=True)
    else:
        allr = rec
    allr = allr.drop_duplicates(subset=["代码", "上榜日"], keep="last")
    allr = allr.sort_values(["上榜日", "rank"] if "rank" in allr.columns else ["上榜日"],
                            kind="mergesort").reset_index(drop=True)
    allr.to_parquet(hist_fp, index=False)
    log.append(f"\n预测已存档 → {hist_fp}（累计 {len(allr):,} 行）")
    return log


def backfill_predict(df: pd.DataFrame, oos: pd.DataFrame, deploy: dict,
                     feats: list[str], log: list[str],
                     days: int | None = 20) -> None:
    """补跑漏掉的预测。

    补跑不是回测：下面有一道 cutoff 截断，只补训练截止之后的日子，
    那些标签模型一条都没见过，属于真样本外。

    事后补跑之所以成立：模型是固定的末折模型（训练截止 2025-12-18），
    特征全部是 T 日盘后可得（无 shift(-k)、无全表标准化、截面按当日分组），
    LightGBM 预测又是确定性的 —— 只要特征代码版本没变，
    重算出来的分数与当天跑完全一致。

    唯一不等价的地方就是那个「代码版本」：如果补跑跨越了一次特征修改，
    这批分数会偏乐观。标 backfilled=1 就是为了能把它们和真落盘分开看。

    days=None 表示从存档最后一天一直补到数据集最后一天（不限跨度）。
    """
    hist_fp = Path("data/processed/forecast_history.parquet")
    have: set[str] = set()
    if hist_fp.exists():
        h = pd.read_parquet(hist_fp)
        h["上榜日"] = pd.to_datetime(h["上榜日"])
        have = set(h["上榜日"].dt.strftime("%Y-%m-%d").unique())

    alld_all = sorted(df["上榜日"].dt.strftime("%Y-%m-%d").unique())
    if days is None:
        # 「补全部缺口」= 数据集里所有没有预测记录的日子，不只是存档最后一天之后。
        # 只往后找的话，存档里已经有某一天（比如刚跑过一次），前面的历史就永远不会
        # 被补上 —— 用户要的是「把过去这段一次性补齐」，不是「接着往后记」。
        # 训练截止之前的日子会在下面被裁掉，所以这里放心全扫。
        alld = alld_all
        log.append(f"\n=== 补跑预测：检查数据集全部 {len(alld)} 个交易日 ===")
    else:
        alld = alld_all[-days:]
        log.append(f"\n=== 补跑预测：最近 {len(alld)} 个交易日里缺 "
                   f"{sum(1 for d in alld if d not in have)} 天 ===")

    # 只补模型训练截止之后的日子。截止之前的样本模型是「见过」的，
    # 补出来的分数属于样本内，系统性偏高，拿去当验证结论就是自欺欺人。
    cutoff = pd.Timestamp(deploy["cutoff"])
    n_before = len(alld)
    alld = [d for d in alld if pd.Timestamp(d) > cutoff]
    if n_before > len(alld):
        log.append(f"  跳过 {n_before - len(alld)} 天：在训练截止 {deploy['cutoff']} 之前，"
                   "补跑属于样本内（分数虚高），不能当验证用。")

    todo = [d for d in alld if d not in have]
    if not todo:
        log.append("  无缺口，不需要补。")
        return

    for d in todo:
        sub = df[df["上榜日"].dt.strftime("%Y-%m-%d") == d].copy()
        if not len(sub):
            continue
        log.extend(forecast_latest(oos, deploy, feats, 5, pend_df=sub,
                                   backfilled=1, quiet=True))
    log.append(f"  已补 {len(todo)} 天：{todo[0]} ~ {todo[-1]}")
    log.append("  补跑样本在存档里标 backfilled=1，验证时可与真落盘样本分开看。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="输出该交易日的预测表")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--no-rank", action="store_true", help="退回纯二分类，用于对照")
    ap.add_argument("--no-pending", action="store_true",
                    help="不预测最新待定日（只跑回测）")
    ap.add_argument("--core-only", action="store_true",
                    help="只保留核心池（单日涨幅榜+三日涨幅榜），旧口径对照")
    ap.add_argument("--backfill", type=int, nargs="?", const=-1, default=0,
                    metavar="N",
                    help="补跑漏掉的预测：不加数字=补全部缺口，加数字=只补最近 N 天"
                         "（默认 0 = 不补）")
    args = ap.parse_args()

    log = ["=== 每日预测：T+1 涨停 / ≥5% 概率 ==="]
    df = pd.read_parquet(DATA)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    df = df.sort_values("上榜日").reset_index(drop=True)
    df = df[df["y_limit"].notna()].reset_index(drop=True)
    if args.core_only:
        df = df[df["in_core_pool"] == 1].reset_index(drop=True)
        log.append("【--core-only：只保留核心池，旧口径】")

    feats = [c for c in available_features(df)
             if not c.startswith("y_") and c not in ("ret_t1", "gap", "intraday",
                                                     "y_open_profit", "can_buy")]
    log.append(f"样本 {len(df):,} | 特征 {len(feats)} | "
               f"涨停率 {df['y_limit'].mean()*100:.1f}% | ≥5%率 {df['y_5pct'].mean()*100:.1f}%")
    log.append("≥5% 打分 = LambdaRank（按日分组、相关度 0/1/2/3、truncation=5、leaves=15）"
               + ("　【--no-rank：已退回纯二分类】" if args.no_rank else ""))

    log.append("\n--- 滚动验证（每年一折，embargo 10 日）---")
    check_fold_coverage(df, log)
    oos, deploy = walk_forward(df, feats, log, use_rank=not args.no_rank)
    if oos.empty:
        print("\n".join(log))
        return

    # ---------------- 校准 ----------------
    log.append("\n--- 概率校准（按年滚动 isotonic，只用更早年份的样本外预测）---")
    oos["p_limit_cal"], ok_lim = calibrate_by_year(oos, "p_limit", "y_limit")
    # 排序分数的绝对位置会随模型版本平移，校准窗口只用上一年（实测头部偏差更小）
    p5, ok5 = calibrate_by_year(oos, "s_5pct", "y_5pct", mode="prev_year")
    oos["p_5pct_cal"] = np.where(ok5, p5, oos["p_5pct_bin"])
    oos["p_5pct_ok"] = ok5
    if (~ok5).any():
        log.append(f"注：{int((~ok5).sum()):,} 条（{int(oos.loc[~ok5, '上榜日'].dt.year.min())} 年）"
                   "没有历史可校准，P(≥5%) 退回二分类概率，仅影响最早一折的回测")

    log.append("\np_limit_cal（y_limit）")
    log.append(reliability(oos, "p_limit_cal", "y_limit").to_string())
    log.append(f"\np_5pct_cal（y_5pct，只统计可校准的 {int(ok5.sum()):,} 条，"
               "2023 年的兜底行不计入）")
    log.append(reliability(oos[ok5], "p_5pct_cal", "y_5pct").to_string())

    for col, lab, ok in [("p_limit_cal", "y_limit", ok_lim), ("p_5pct_cal", "y_5pct", ok5)]:
        h = head_bias(oos[ok], "s_5pct" if lab == "y_5pct" else "p_limit", col, lab, 1)
        log.append(f"{lab} 头部（每日第 1 名）：预测 {h['预测']}% vs 实际 {h['实际']}% "
                   f"（{h['偏差pp']:+.1f}pp，{h['笔数']} 天）")
    bad = monotonic_violations(oos[ok5], "s_5pct", "p_5pct_cal")
    log.append(f"保序性检查（按年、年内按分数升序）：违反单调的点 {bad} 个")

    # ---------------- Top-K ----------------
    log.append("\n--- Top-K 命中率（样本外，按日取前 K，按 5% 分数排序）---")
    rows = []
    for k in (1, 3, 5, 10):
        t = topk(oos, "s_5pct", k)
        rows.append({"TopK": k, "笔数": len(t),
                     "涨停率": round(float(t["y_limit"].mean()) * 100, 1),
                     "≥5%率": round(float(t["y_5pct"].mean()) * 100, 1),
                     "次日均涨": round(float(t["ret_t1"].mean()), 2),
                     "次日中位": round(float(t["ret_t1"].median()), 2)})
    rows.append({"TopK": "全池", "笔数": len(oos),
                 "涨停率": round(float(oos["y_limit"].mean()) * 100, 1),
                 "≥5%率": round(float(oos["y_5pct"].mean()) * 100, 1),
                 "次日均涨": round(float(oos["ret_t1"].mean()), 2),
                 "次日中位": round(float(oos["ret_t1"].median()), 2)})
    log.append(pd.DataFrame(rows).to_string(index=False))

    oos = mark_extreme_days(oos)
    oos.to_parquet(OUT, index=False)
    log.append(f"\n写入 {OUT}")

    # ---------------- 单日预测表（历史回测） ----------------
    if args.date:
        day = oos[oos["上榜日"] == pd.Timestamp(args.date)].copy()
        if day.empty:
            avail = sorted(oos["上榜日"].dt.strftime("%Y-%m-%d").unique())[-5:]
            log.append(f"\n{args.date} 无样本外预测。最近可用日期：{avail}")
        else:
            render_day(day, f"{args.date} 盘后预测 · T+1 交易日", log, args.top)

    # ---------------- 最新一天：真正拿去用的那个预测 ----------------
    if not args.no_pending:
        log.extend(forecast_latest(oos, deploy, feats, args.top,
                                   core_only=args.core_only))

    # ---------------- 补跑：把漏掉的交易日按同一口径重算并存档 ----------------
    if args.backfill:
        backfill_predict(df, oos, deploy, feats, log,
                         days=None if args.backfill < 0 else args.backfill)

    REPORT.write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
