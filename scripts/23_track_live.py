"""实盘跟踪：把每日存档的预测和事后实际结果对齐，回答「模型还行不行」。

和回测的区别：回测是拿历史数据重放，这里是**预测先落盘、结果后到**。
真落盘中间没有回旋余地；补跑虽然事后算，但同样只用当日及以前的数据，
模型也冻结在训练截止之前，信息集与真落盘等价 —— 差别只在特征代码版本。

用法：
    ./.venv/Scripts/python.exe scripts/23_track_live.py
    ./.venv/Scripts/python.exe scripts/23_track_live.py --exclude-extreme
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data/processed/forecast_history.parquet"
OOS = ROOT / "data/processed/forecast_oos.parquet"   # 复核口径：walk_forward 滚动样本外
DATA = ROOT / "data/processed/dataset_v1.parquet"
DAILY = ROOT / "data/raw/daily"
OUT = ROOT / "data/processed/live_track_report.txt"
DETAIL = ROOT / "data/processed/live_track_detail.csv"
MD = ROOT / "Daily Situation.md"

# 买点规则（2026-12-01 由 2023-2026 样本外回测确定）：
#   P(涨停) >= 60% 且 预期开盘跳空 <= 0，次日开盘涨幅 <= 3% 才买，
#   T+1 开盘买、T+2 开盘卖。
# 样本外 106 笔：胜率 95.3%、均值 +11.12%。对照实验显示「低开买入」本身是负的
# （-0.72%），收益全部来自 P(涨停) 这一层，pred_gap 单独只值 +0.32pp。
TRADE_P = 0.60
TRADE_GAP = 0.0
BUY_GAP_MAX = 3.0

# 双边成本（%）：佣金约 0.02~0.03% ×2 + 印花税 0.05%（卖出）+ 过户费 0.001% ×2
# ≈ 0.12%，取 0.3% 是给滑点和四舍五入留余量。不算它是自欺欺人：
# 单笔均值 7% 时无所谓，但止损判定按「收益<=0 算连亏」、均值下限 1.5%/3%，
# 0.3pp 足以把几笔从赚变成亏、把均值从 3.1% 压到 2.8%，直接影响要不要停手。
COST_PCT = 0.3


def round_cent(value: float) -> float:
    """四舍五入到分，必须用 ROUND_HALF_UP。

    内置 round() 是银行家舍入：8.345 → 8.34，而报价规则要 8.35。
    对挂单价这种「差一分钱就是能不能成交」的数，方向不确定等于没算准。
    和 src/labels/limit_price.py 保持同一套写法。
    """
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def trade_return(o1: float, o2: float, cost: float = COST_PCT,
                 c1: float | None = None, pc2: float | None = None
                 ) -> tuple[float, float]:
    """开盘买、T+2 开盘卖的一次交易，返回 (净收益%, 毛收益%)。

    除权日必须拆两段算：`(T1收/T1开) × (T2开/T2前收) - 1`。
    直接 `T2开/T1开` 会把 10 送 10 记成 -50%，一次就把均值打到停用线以下。
    `T2前收` 是交易所口径（除权后调整过的），拿它当桥梁就自动衔接了除权；
    停牌/缺数据时传 None，退回简单比值。

    成本按「两边都从成交额里扣」算：`ratio*(1-c) - 1`，不是简单减 c。
    单笔 10% 时两者差 0.03pp，看着无所谓；但止损判定是拿这些数比阈值，
    口径写错一次就要重算所有历史。
    """
    if c1 is not None and pc2 is not None and pc2 > 0:
        # 东财/新浪日线的 preclose 恒等于未复权昨收，若 T+2 发生大比例送转除权且数据源未调整 preclose，
        # |o2 / pc2 - 1| 会超过 12%（主板涨跌停 ±10%），此时无法在缺复权因子时算准真实收益，返回 NaN。
        if abs(o2 / pc2 - 1) > 0.12:
            return np.nan, np.nan
        ratio = (c1 / o1) * (o2 / pc2)
    else:
        ratio = o2 / o1
    gross = (ratio - 1) * 100
    net = (ratio * (1 - cost / 100) - 1) * 100
    return net, gross

# 纸面跟踪：独立审查的网格最优是 P>=70% 且 pred_gap<=-1，但那是从同一批数据里
# 挑出来的（二次过拟合，n=22 的置信区间和当前配置重叠），所以不换参数，
# 只并行记录这一组会不会更好。不动真钱，攒够样本再比。
PAPER_P, PAPER_GAP = 0.70, -1.0

# 逐日表的「实际开盘」列从这一数据日起渲染。更早的节维持原样 ——
# 历史记录不回头改，改动只对新产生的日子生效。
ACTUAL_OPEN_FROM = pd.Timestamp("2026-12-01")

# 回测基准（2023-01 ~ 2026-11 样本外，943 个交易日，**全池口径**）。
# 实盘偏离这些数就要警惕。
#
# 2026-12-02 订正：原来这组数是**核心池**口径（0.598 / 0.501 / 0.650 / 0.249），
# 可实盘走的是全池 —— 报告里「Top1 68.3% vs 回测 59.8%」看着超额 +8.5pp，
# 真实只有 +1pp。这种虚高最容易让人误以为模型还在超预期发挥。
# 现在的值全部从 forecast_oos.parquet 按全池重算，与 16 的 Top-K 表逐位一致：
#   top*k  = 按日取 s_5pct 前 k 名，笔数口径命中率（944/2832 笔）
#   pool   = 全部 36,152 行的基准涨停率
#   auc*   = pooled AUC，与下面 a_lim / a_5 的算法一致，可直接比：
#            auc_limit 用 p_limit_cal（绝对概率），auc_5pct 用 s_5pct（组内排序分）
#
# 这组数会随数据增长漂：每多一个交易日，样本 +30~50 行，六个数在小数点后第四位动。
# 所以 test_backtest_constants 用的是 ±0.01 的容差，不是逐位相等 —— 它要拦的是
# 「拿错口径/手写死数字」，不是拦数据变多。真漂到超过 1pp，说明该重新核一遍了。
BACKTEST = {"top1_limit": 0.5985, "top3_limit": 0.5113, "top1_5pct": 0.6536,
            "auc_limit": 0.7722, "auc_5pct": 0.7056, "pool_limit": 0.1657}


GAP_BINS = [(-np.inf, -3.0, "≤-3%"), (-3.0, -1.0, "-3~-1%"),
            (-1.0, 1.0, "-1~1%"), (1.0, 3.0, "1~3%"), (3.0, np.inf, ">3%")]


def gap_quality(d: pd.DataFrame) -> dict | None:
    """预期开盘（pred_gap）与实际开盘（gap）的吻合度。

    买点规则的第一道门槛就是 pred_gap<=0，这个数准不准直接决定候选池质量，
    而它在逐日表里只能一行行看，所以单列一段汇总。

    「低开命中」不能孤立看：如果样本里本来就多数低开，命中率高不代表预测有用。
    所以同时给全样本实际<=0 的比例作基准，两者之差才是信息量。
    """
    if not {"pred_gap", "gap"} <= set(d.columns):
        return None
    s = d[["pred_gap", "gap"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(s) < 50:
        return None
    p = s["pred_gap"].to_numpy(dtype=float)
    a = s["gap"].to_numpy(dtype=float)
    out = {
        "n": len(s),
        "corr": (float(np.corrcoef(p, a)[0, 1])
                 if p.std() > 0 and a.std() > 0 else np.nan),
        "mae": float(np.abs(p - a).mean()),
        "bias": float((p - a).mean()),          # 正数 = 预测偏高
        "dir": float(((p > 0) == (a > 0)).mean()),
        "base_neg": float((a <= 0).mean()),
        "buckets": [],
    }
    m = p <= 0
    if int(m.sum()) >= 20:
        out["n_pred_neg"] = int(m.sum())
        out["hit_neg"] = float((a[m] <= 0).mean())
    for lo, hi, lab in GAP_BINS:
        k = (p >= lo) & (p < hi)
        if int(k.sum()):
            out["buckets"].append((lab, int(k.sum()), float(a[k].mean()),
                                   float(np.median(a[k]))))
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 区间。n 很小时比正态近似可靠得多。"""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = p + z ** 2 / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return ((c - h) / d, (c + h) / d)


def mde(n: int, p0: float, power: float = 0.8, alpha: float = 0.05) -> float:
    """n 个观测、真实水平掉到多少才可能被检出（单边）。

    这是「多久能下结论」的量化答案：n 天只能检出 mde 这么大的下滑，
    更小的差异和噪声分不开。
    """
    if n == 0:
        return np.nan
    return (norm.ppf(1 - alpha) + norm.ppf(power)) * np.sqrt(p0 * (1 - p0) / n)


def days_needed(delta: float, p0: float, power: float = 0.8,
                alpha: float = 0.05) -> int:
    """要检出 delta 这么大的下滑，需要多少个观测日。"""
    p1 = p0 - delta
    za, zb = norm.ppf(1 - alpha), norm.ppf(power)
    num = (za * np.sqrt(p0 * (1 - p0)) + zb * np.sqrt(p1 * (1 - p1))) ** 2
    return int(np.ceil(num / delta ** 2))


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """秩和法算 AUC，避免为几十个点引入 sklearn 依赖。"""
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    ok = ~(np.isnan(s) | np.isnan(y))
    y, s = y[ok], s[ok]
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def trading_days() -> tuple[dict, dict]:
    """交易日历 → (下一交易日映射, 下下交易日映射)。

    日历取三处并集：000001 日线、数据集里的 date / next_date。
    只看日线的话，日线更新滞后一天（实测 2026-12-01 时日线还停在 11-26，
    但存档已经有 11-30）就会把目标日算成 N/A。next_date 是真实成交日，
    比 BDay 可靠得多 —— 后者不认识节假日和调休。
    """
    days: set[pd.Timestamp] = set()
    fp = DAILY / "000001.parquet"
    if fp.exists():
        k = pd.read_parquet(fp, columns=["date"])
        days |= {pd.Timestamp(x) for x in
                 pd.to_datetime(k["date"]).dt.normalize().unique()}
    if DATA.exists():
        d = pd.read_parquet(DATA, columns=["date", "next_date"])
        for c in ("date", "next_date"):
            s = pd.to_datetime(d[c], errors="coerce").dropna()
            days |= {pd.Timestamp(x) for x in s.dt.normalize().unique()}
    if HIST.exists():
        h = pd.read_parquet(HIST, columns=["上榜日"])
        days |= {pd.Timestamp(x) for x in
                 pd.to_datetime(h["上榜日"]).dt.normalize().unique()}
    cal = sorted(days)
    nxt = {cal[i]: cal[i + 1] for i in range(len(cal) - 1)}
    nxt2 = {cal[i]: cal[i + 2] for i in range(len(cal) - 2)}
    return nxt, nxt2


OUTCOME_COLS = ("gap", "ret_t1")   # 存档里要回填的实际结果列


def sync_outcomes(allm: pd.DataFrame, log: list) -> None:
    """把已结算的实际结果写回预测存档。

    存档原来只存预测，每次对账都得跟数据集再 merge 一遍。把实际跳空和次日
    涨跌落回去之后，存档自己就是完整记录 —— 三年后翻出来，不用依赖当时的
    数据集还在不在、字段有没有改过。

    只补空值：补跑写进去的数和这里算的应该是同一个，如果不一样，说明源数据
    被改过，保留第一次落地的那份，才符合「存档」的定义。
    """
    if not HIST.exists() or not len(allm):
        return
    cols = [c for c in ("代码", "上榜日", *OUTCOME_COLS) if c in allm.columns]
    got = (allm[allm["y_limit"].notna()][cols]
           .dropna(subset=[c for c in OUTCOME_COLS if c in cols], how="all")
           .drop_duplicates(["代码", "上榜日"]))
    if not len(got) or not set(OUTCOME_COLS) & set(got.columns):
        return

    h = pd.read_parquet(HIST)
    if not len(h):
        return
    h["上榜日"] = pd.to_datetime(h["上榜日"])
    h["代码"] = h["代码"].astype(str).str.zfill(6)
    n0 = len(h)

    add = got.rename(columns={c: f"__{c}" for c in OUTCOME_COLS if c in got.columns})
    try:
        mg = h.merge(add, on=["代码", "上榜日"], how="left", validate="1:1")
    except Exception as e:                      # 存档有重复键时宁可不动
        log.append(f"  存档回填跳过：{type(e).__name__}（键不唯一）")
        return

    filled_total = 0
    for c in OUTCOME_COLS:
        key = f"__{c}"
        if key not in mg.columns:
            continue
        new = mg.pop(key)
        if c not in mg.columns:
            mg[c] = new
            n = int(new.notna().sum())
            if n:
                log.append(f"  存档新增列 {c}: {n} 行有值")
                filled_total += n
            continue
        need = mg[c].isna() & new.notna()
        n = int(need.sum())
        if n:
            mg.loc[need, c] = new[need]
            log.append(f"  存档回填 {c}: {n} 行")
            filled_total += n

    if len(mg) != n0:
        log.append(f"  存档回填跳过：行数 {n0} → {len(mg)} 不一致")
        return
    if filled_total:
        mg.to_parquet(HIST, index=False)


def find_trades(hist: pd.DataFrame, p_min: float | None = None,
                gap_max: float | None = None) -> pd.DataFrame:
    """扫存档里的买点：P>=60% 且 pred_gap<=0，并回填 T+1/T+2 的真实开盘。

    四态：
      已买     实际开盘 <= 3%，T+2 已出结果，有收益
      待回填   已触发但 T+1 还没到（明天的报告会自动补上）
      不买     实际开盘 > 3%，按规则放弃
      停牌     T+1 那天真的没有交易（日线跨过了这天，就是没这根 K）
      缺数据   日线还没更新到 T+1 —— 是数据问题，不是「你错过了一笔」
    """
    if not len(hist):
        return pd.DataFrame()
    p_min = TRADE_P if p_min is None else p_min
    g_max = TRADE_GAP if gap_max is None else gap_max
    s = hist[(hist["p_limit_cal"] >= p_min)
             & (hist["pred_gap"] <= g_max)].copy()
    if not len(s):
        return pd.DataFrame()

    nxt, nxt2 = trading_days()
    rows = []
    for _, r in s.iterrows():
        day = pd.Timestamp(r["上榜日"]).normalize()
        t1, t2 = nxt.get(day), nxt2.get(day)
        close = pd.to_numeric(r.get("收盘价", np.nan), errors="coerce")
        rec = {
            "上榜日": day, "目标日": t1, "代码": r["代码"],
            "名称": str(r.get("名称", "")), "P": float(r["p_limit_cal"]),
            "pred_gap": float(r["pred_gap"]), "收盘价": close,
            # 竞价挂单上限：超过这个价就不买（收盘 ×1.03，四舍五入到分）
            "竞价上限": (round_cent(close * (1 + BUY_GAP_MAX / 100))
                         if pd.notna(close) else np.nan),
            "状态": "待回填",
        }
        # 极端日只剔「真正未涨停的非核心池」票。核心池或当日真涨停（p_is_zt==1）的票照常保留。
        if ("extreme" in r.index and r.get("extreme") == 1
                and r.get("in_core_pool", 1) != 1 and r.get("p_is_zt", 0) != 1):
            rec["状态"] = "极端日"
            rows.append(rec)
            continue
        fp = DAILY / f"{r['代码']}.parquet"
        if not fp.exists() or t1 is None:
            rows.append(rec)
            continue
        k = pd.read_parquet(fp, columns=["date", "open", "close", "preclose"])
        k["date"] = pd.to_datetime(k["date"]).dt.normalize()
        k = k.drop_duplicates("date").set_index("date")
        if t1 not in k.index:
            # 不能说「停牌」了事。raw/daily 是按需更新的（只更新上榜股），
            # 网络超时漏补也会走到这里 —— 把「数据没更新」说成「停牌，买不到」
            # 会让人以为错过了一笔交易。用日线的覆盖范围来区分：
            #   日线已经跨过 T+1 却没有这天 → 当天真没交易（停牌）
            #   日线还没到 T+1           → 数据问题，且要看日期到没到
            today = pd.Timestamp.now().normalize()
            if t1 > k.index.max():
                rec["状态"] = "缺数据" if t1 < today else "待回填"
            else:
                rec["状态"] = "停牌"
            rows.append(rec)
            continue
        o1 = float(k.loc[t1, "open"])
        pc1 = float(k.loc[t1, "preclose"])
        rec["gap"] = (o1 / pc1 - 1) * 100
        rec["T1开"] = o1
        if abs(rec["gap"]) > 12.0:
            rec["状态"] = "除权缺因子"
        elif rec["gap"] > BUY_GAP_MAX:
            rec["状态"] = "不买"
        elif t2 is None or t2 not in k.index:
            # T+2 已经过去却查不到 K 线 → 是日线没更新（raw/daily 按需更新，
            # 只更新上榜股），不是「还没到」。这两种要分开，否则永远显示待回填。
            today = pd.Timestamp.now().normalize()
            rec["状态"] = "待回填" if (t2 is not None and t2 >= today) else "缺数据"
        else:
            o2 = float(k.loc[t2, "open"])
            rec["T2开"] = o2
            # 毛收益留着做对照；收益扣双边成本，止损判定用净的。
            # 传 T1收盘 / T2前收 是为了除权日能拆两段，不是多此一举。
            net, gross = trade_return(
                o1, o2, c1=float(k.loc[t1, "close"]), pc2=float(k.loc[t2, "preclose"]))
            if np.isnan(net):
                rec["状态"] = "除权缺因子"
            else:
                rec["收益"], rec["毛收益"] = net, gross
                rec["状态"] = "已买"
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("上榜日").reset_index(drop=True)


def load(exclude_extreme: bool) -> tuple[pd.DataFrame, list[str]]:
    log: list[str] = []
    if not HIST.exists():
        return pd.DataFrame(), pd.DataFrame(), ["还没有任何预测存档，先跑一次 16_daily_forecast.py"]

    hist = pd.read_parquet(HIST)
    hist["上榜日"] = pd.to_datetime(hist["上榜日"])
    df = pd.read_parquet(DATA)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    df["代码"] = df["代码"].astype(str).str.zfill(6)
    hist["代码"] = hist["代码"].astype(str).str.zfill(6)

    keep = ["代码", "上榜日", "y_limit", "y_5pct", "ret_t1", "gap", "y_limit_tradable"]
    real = df[[c for c in keep if c in df.columns]].drop_duplicates(["代码", "上榜日"])
    # 存档自己也可能带 gap / ret_t1（sync_outcomes 回填的），merge 会撞出 _x/_y。
    # 以 dataset 为准，dataset 缺了才退回存档 —— 数据集是权威源，存档只是记录。
    m = hist.merge(real, on=["代码", "上榜日"], how="left", suffixes=("_arc", ""))
    for c in [c for c in keep if f"{c}_arc" in m.columns]:
        m[c] = m[c].combine_first(m[f"{c}_arc"])
        m = m.drop(columns=[f"{c}_arc"])

    if exclude_extreme and "extreme" in m.columns:
        n0 = m["上榜日"].nunique()
        # 只剔真正未涨停的非核心池行：核心池或当日真涨停股照常保留
        core = (
            (m["in_core_pool"] == 1 if "in_core_pool" in m.columns else True)
            | (m["p_is_zt"].fillna(0) == 1 if "p_is_zt" in m.columns else False)
        )
        m = m[~((m["extreme"].fillna(0) == 1) & (~core))]
        log.append(f"已剔除极端日的未涨停非核心池票：{n0} → {m['上榜日'].nunique()} 个交易日\n")

    log.append(f"存档 {len(hist):,} 行 / {hist['上榜日'].nunique()} 个交易日")
    done = m[m["y_limit"].notna()]
    log.append(f"已有结果 {len(done):,} 行 / {done['上榜日'].nunique()} 个交易日")
    pend = m[m["y_limit"].isna()]
    if len(pend):
        ds = sorted(pend["上榜日"].dt.strftime("%Y-%m-%d").unique())
        log.append(f"待出结果 {len(pend):,} 行（{', '.join(ds)}）—— 次日收盘后才会进数据集")
    return done, m, log


def per_day(d: pd.DataFrame) -> pd.DataFrame:
    """一个交易日一行。Top-K 按生产口径 s_5pct 排（不是按 p_limit）。"""
    if not len(d):
        return pd.DataFrame()
    rows = []
    for day, g in d.groupby("上榜日"):
        g = g.sort_values("s_5pct", ascending=False)
        t1, t3 = g.head(1), g.head(3)
        tradable = g["y_limit_tradable"].notna() if "y_limit_tradable" in g else None
        rows.append({
            "上榜日": day,
            "候选数": len(g),
            "基准涨停率": g["y_limit"].mean(),
            "Top1代码": t1["代码"].iloc[0],
            "Top1名称": str(t1["名称"].iloc[0]) if "名称" in t1 else "",
            "Top1预测涨停": float(t1["p_limit_cal"].iloc[0]),
            "Top1预测5pct": float(t1["p_5pct_cal"].iloc[0]),
            "Top1涨停": int(t1["y_limit"].iloc[0]),
            "Top1_5pct": int(t1["y_5pct"].iloc[0]),
            "Top1次日涨幅": float(t1["ret_t1"].iloc[0]),
            "Top1可买": int(tradable.iloc[0]) if tradable is not None else np.nan,
            "Top3涨停率": float(t3["y_limit"].mean()),
            "Top3_5pct率": float(t3["y_5pct"].mean()),
            # 命中数与观测数单独留着，给 Wilson 区间用。
            # 不能用「率 × 3 × 天数」反推：候选不足 3 只的日子分母是实际只数，
            # 反推会把样本量放大成 3 倍、区间算窄（反过来写死 n_day 则算宽）。
            "Top3命中": int(t3["y_limit"].sum()),
            "Top3样本": int(len(t3)),
            "极端日": int(g["extreme"].iloc[0]) if "extreme" in g else 0,
        })
    return pd.DataFrame(rows).sort_values("上榜日").reset_index(drop=True)


def calibrate_table(d: pd.DataFrame, prob: str, label: str) -> pd.DataFrame:
    bins = [0, .2, .4, .6, .8, 1.0001]
    cuts = pd.cut(d[prob], bins, right=False,
                  labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"])
    g = d.groupby(cuts, observed=True).agg(
        笔数=(label, "size"), 预测均值=(prob, "mean"), 实际=(label, "mean"))
    g["偏差pp"] = (g["预测均值"] - g["实际"]) * 100
    g["预测均值"] = g["预测均值"] * 100
    g["实际"] = g["实际"] * 100
    g.index.name = "预测概率区间"
    return g.round(1)


WEEK = "一二三四五六日"


# 退出规则：策略衰减时主动降档，不靠人盯盘时才发现。
# 阈值来自独立审查（_tmp/INDEPENDENT_AUDIT.md 6.5 节）。
STOP_WINDOW = 20          # 滚动窗口（笔）
STOP_MIN_N = 15           # 窗口不足这么多笔就不下结论，避免上线初期误报
STOP_STREAK_HALT, STOP_STREAK_WARN = 5, 3
STOP_WIN_HALT, STOP_WIN_WARN = 0.55, 0.60
STOP_MEAN_HALT, STOP_MEAN_WARN = 1.5, 3.0


def stop_loss_state(trades: pd.DataFrame) -> dict:
    """当前该不该继续按规则下单。

    只看「已买」的笔（真正成交并结算的），按上榜日排序；连亏从最后一笔
    往前数。滚动窗口不足 STOP_MIN_N 笔时只报状态不报警 —— 上线初期样本少，
    报警会变成狼来了，反而让它失去意义。
    """
    out = {"level": "正常", "reason": [], "streak": 0,
           "win": np.nan, "mean": np.nan, "n": 0, "n_all": 0}
    if trades is None or not len(trades):
        return out
    done = trades[trades["状态"] == "已买"].sort_values("上榜日")
    if not len(done):
        return out
    r = done["收益"].to_numpy(dtype=float)
    out["n_all"] = len(r)

    streak = 0
    for v in r[::-1]:
        if v <= 0:
            streak += 1
        else:
            break
    out["streak"] = streak

    win = r[-STOP_WINDOW:]
    out["n"] = len(win)
    if len(win) >= STOP_MIN_N:
        out["win"] = float((win > 0).mean())
        out["mean"] = float(win.mean())

    halt: list[str] = []
    warn: list[str] = []
    if streak >= STOP_STREAK_HALT:
        halt.append(f"连续亏损 {streak} 笔（停用线 {STOP_STREAK_HALT}）")
    elif streak >= STOP_STREAK_WARN:
        warn.append(f"连续亏损 {streak} 笔（警戒线 {STOP_STREAK_WARN}）")

    if not np.isnan(out["win"]):
        w, m = out["win"], out["mean"]
        if w < STOP_WIN_HALT:
            halt.append(f"滚动 {STOP_WINDOW} 笔胜率 {w * 100:.0f}%"
                        f"（下限 {STOP_WIN_HALT * 100:.0f}%）")
        elif w < STOP_WIN_WARN:
            warn.append(f"滚动 {STOP_WINDOW} 笔胜率 {w * 100:.0f}%"
                        f"（警戒 {STOP_WIN_WARN * 100:.0f}%）")
        if m < STOP_MEAN_HALT:
            halt.append(f"滚动 {STOP_WINDOW} 笔均值 {m:+.1f}%"
                        f"（下限 {STOP_MEAN_HALT:+.1f}%）")
        elif m < STOP_MEAN_WARN:
            warn.append(f"滚动 {STOP_WINDOW} 笔均值 {m:+.1f}%"
                        f"（警戒 {STOP_MEAN_WARN:+.1f}%）")

    out["level"] = "停用" if halt else ("警戒" if warn else "正常")
    out["reason"] = halt or warn
    return out


_OOS_CACHE: dict | None = None


def oos_stop_state() -> dict | None:
    """复核口径的止损状态：用 walk_forward 的滚动样本外预测重算同一套买点。

    和存档口径差两层：样本量（150 vs 55 笔）和预测版本（pred_gap 来自另一次
    训练，选中的票约一半不同）。两边冲突说明结论对样本选择敏感 —— 这种时候
    取保守的那个，别把乐观的当结论。

    **必须剔掉极端日**。极端日的判定在 16 的 `_finish_forecast` 里：当天全池
    概率严重外推（2026-11-27 把「当天跌 10%」的票算成 78% 涨停），live 只输出
    核心池，23 的 find_trades 又把 extreme==1 的行标成「极端日」跳过。复核口径
    如果照单全收，等于凭空交易一批实盘不会买的票 —— 2026-12-02 实测：只消
    11-27 / 11-30 这 6 笔，滚动 20 笔就从 +3.2% / 70% 变成 −0.2% / 50%，
    直接把结论从「正常」打成「停用」。

    代价是每次多读约一百只票的日线，几秒钟；结果缓存在进程内，只算一次。
    """
    global _OOS_CACHE
    if _OOS_CACHE is not None:
        return _OOS_CACHE
    if not OOS.exists():
        return None
    cols = ["上榜日", "代码", "p_limit_cal", "pred_gap", "gap"]
    try:
        o = pd.read_parquet(OOS)
    except (OSError, ValueError):
        return None
    for c, fill in (("extreme", np.nan), ("in_core_pool", 1), ("p_is_zt", 0)):
        if c not in o.columns:
            o[c] = fill
    o = o[cols + ["extreme", "in_core_pool", "p_is_zt"]]
    o["上榜日"] = pd.to_datetime(o["上榜日"]).dt.normalize()
    o["代码"] = o["代码"].astype(str).str.zfill(6)

    n_extreme = 0
    if o["extreme"].notna().any():
        # 只剔真正未涨停的非核心池：核心池与当日涨停股照常保留
        hit = (o["extreme"] == 1) & (o["in_core_pool"] != 1) & (o["p_is_zt"].fillna(0) != 1)
        n_extreme = int(o.loc[hit, "上榜日"].nunique())
        o = o[~hit]

    s = o[(o["p_limit_cal"] >= TRADE_P) & (o["pred_gap"] <= TRADE_GAP)
          & (o["gap"] <= BUY_GAP_MAX)]
    if not len(s):
        return None

    rows, cache = [], {}
    for _, r in s.iterrows():
        code, day = r["代码"], r["上榜日"]
        if code not in cache:
            fp = DAILY / f"{code}.parquet"
            if fp.exists():
                k = pd.read_parquet(fp, columns=["date", "open", "close", "preclose"])
                k["date"] = pd.to_datetime(k["date"]).dt.normalize()
                cache[code] = (k.drop_duplicates("date")
                                .sort_values("date").reset_index(drop=True))
            else:
                cache[code] = None
        k = cache[code]
        if k is None:
            continue
        hit = k.index[k["date"] == day]
        if not len(hit):
            continue
        i = int(hit[0])
        if i + 2 >= len(k):
            continue
        o1, o2 = float(k.loc[i + 1, "open"]), float(k.loc[i + 2, "open"])
        if o1 <= 0:
            continue
        # 与 find_trades 同一套除权衔接口径，否则两个口径会算成两套收益
        pc1 = float(k.loc[i + 1, "preclose"])
        if pc1 > 0 and abs(o1 / pc1 - 1) > 0.12:
            continue
        net, _ = trade_return(o1, o2, c1=float(k.loc[i + 1, "close"]),
                              pc2=float(k.loc[i + 2, "preclose"]))
        if np.isnan(net):
            continue
        rows.append({"上榜日": day, "状态": "已买", "收益": net})

    _OOS_CACHE = stop_loss_state(pd.DataFrame(rows)) if rows else None
    if _OOS_CACHE is not None:
        _OOS_CACHE["n_extreme_days"] = n_extreme
    return _OOS_CACHE


_LEVEL_ORDER = {"正常": 0, "警戒": 1, "停用": 2}


def combine_states(primary: dict, peer: dict | None) -> dict:
    """两个口径取保守：任一边更严重就按严重的算。

    存档样本少、还含补跑，容易偏乐观；复核样本多，但预测来自另一版模型。
    两边都不是真正的实盘记录，冲突时按更差的一档处理 —— 风控宁可早一步。
    """
    if peer is None:
        return primary
    out = dict(primary)
    out["peer"] = peer
    out["diverged"] = peer["level"] != primary["level"]
    # 覆盖 level 之前先记住主口径自己的判定，否则下面会把「存档：正常」
    # 渲染成合并后的「存档：警戒」，两个口径看起来都触发了。
    out["_primary_level"] = primary["level"]
    if _LEVEL_ORDER[peer["level"]] > _LEVEL_ORDER[primary["level"]]:
        out["level"] = peer["level"]
        out["reason"] = peer["reason"]      # 来源由标题里的「— 复核口径触发」标明
        out["_from"] = "复核"
    else:
        out["_from"] = "存档"
    return out


def _fmt_state(st: dict) -> str:
    s = f"{st['n_all']} 笔 · 连亏 {st['streak']}"
    if not np.isnan(st["win"]):
        s += (f" · 滚动 {st['n']} 笔胜率 {st['win'] * 100:.0f}%"
              f"、均值 {st['mean']:+.1f}%")
    return s


def render_stop_state(st: dict, md: bool = True) -> list[str]:
    """退出规则的状态条。正常也写一行 —— 让人知道系统在盯，而不是沉默。

    带 peer 时同时列出两个口径：只看一个，很可能看到的是乐观的那个。
    """
    peer = st.get("peer")
    if st["level"] == "停用":
        head = f"**【停用】{'；'.join(st['reason'])}**"
        body = ("按退出规则，**现在不要按这条规则下单**。先复核行情结构、"
                "模型校准和成交质量，确认不是执行问题后再决定是否重启。")
    elif st["level"] == "警戒":
        head = f"**【警戒】{'；'.join(st['reason'])}**"
        body = "建议减半仓位，并逐笔复核这几笔是规则失效还是执行偏差。"
    else:
        head = "**退出规则：正常**"
        body = ""

    if peer is not None and st.get("diverged"):
        head += f"　— {st.get('_from', '')}口径触发，两口径不一致，按保守的算"

    lines: list[str] = []
    if peer is None:
        lines.append(f"已结算 {st['n_all']} 笔 · 连亏 {st['streak']} 笔"
                     + (f" · 滚动 {st['n']} 笔胜率 {st['win'] * 100:.0f}%"
                        f"、均值 {st['mean']:+.1f}%"
                        if not np.isnan(st["win"]) else ""))
    else:
        # 存档在前（那是每日报告的主口径），复核在后作对照
        lines.append(f"存档：{st.get('_primary_level', st['level'])} · {_fmt_state(st)}")
        lines.append(f"复核：{peer['level']} · {_fmt_state(peer)}")
        if peer.get("n_extreme_days"):
            lines.append(f"　　复核已剔除 {peer['n_extreme_days']} 个极端日的非核心池票"
                         "（那些天实盘只给核心池，非核心池不建仓）")
        if st.get("diverged"):
            lines.append("两个口径结论不同时取更差的一档 —— 存档样本少且含补跑，"
                         "复核预测来自另一版模型，谁都不算真正的实盘记录。")

    if not md:
        out = [f"  状态：{st['level']}"]
        out.extend(f"    {x}" for x in lines)
        if st["reason"]:
            out.append(f"    触发：{'；'.join(st['reason'])}")
        return out

    out = [f"> {head}"]
    if body:
        out.append(f"> {body}")
    out.extend(f"> {x}" for x in lines)
    out.append("")
    return out


def _paper_line(paper: pd.DataFrame | None, last: pd.Timestamp) -> list[str]:
    """今晚纸面组合会选中谁。只记录，永远不下单。"""
    if paper is None or not len(paper):
        return []
    pr = paper[paper["上榜日"] == last]
    if not len(pr):
        return []
    items = "、".join(
        f"{r['代码']} {str(r['名称'])[:4]}（P {r['P'] * 100:.0f}% / 预期 {r['pred_gap']:+.1f}%）"
        for _, r in pr.head(5).iterrows())
    more = f" 等 {len(pr)} 只" if len(pr) > 5 else ""
    return [f"  纸面组合（P≥70% 且预期≤−1%）命中{more}：{items}　—— 不下单，只记录"]


def tomorrow_hint(trades: pd.DataFrame, allm: pd.DataFrame,
                  paper: pd.DataFrame | None = None) -> list[str]:
    """给「今晚跑完、明早怎么操作」的答案。

    原来打算单独写一个 scan_tomorrow.py，直接并进来更省事：
    省一个临时脚本，也省得 daily.bat 多一行调用。
    """
    if not len(allm):
        return []
    last = pd.Timestamp(allm["上榜日"].max()).normalize()
    nxt, _ = trading_days()
    tgt = nxt.get(last)
    est = ""
    if tgt is None:
        # 日历只到「最近一个已落盘交易日」，最新一天的下一日只能按工作日推。
        # 节假日会差一天，但那天的预测本来就还没跑，不影响判断。
        tgt = last + pd.tseries.offsets.BDay(1)
        est = "（按工作日推，节假日会差一天）"
    L = ["\n=== F 明日操作（买点规则）==="]
    L.append(f"  数据日 {last.date()} → 目标日 {tgt.date()}{est}")
    # 状态放最前面：先回答「还能不能做」，再回答「做哪只」
    st = combine_states(stop_loss_state(trades), oos_stop_state())
    L.extend(render_stop_state(st, md=False))
    if st["level"] == "停用":
        L.append("  【停用】明早不要按这条规则挂单，先复核是不是规则失效。")
    tr = (trades[trades["上榜日"] == last]
          if trades is not None and len(trades) else pd.DataFrame())
    ext = tr[tr["状态"] == "极端日"] if len(tr) else tr
    tr = tr[tr["状态"] != "极端日"] if len(tr) else tr
    if not len(tr):
        L.append("  没有买点：没有同时满足「P≥60%」和「预期开盘≤0」的票。")
        if len(ext):
            names = "、".join(f"{r['代码']} {str(r['名称'])[:4]}"
                             f"（P {r['P'] * 100:.0f}%）" for _, r in ext.iterrows())
            L.append(f"  ⚠ 另有 {len(ext)} 只满足阈值但被极端日规则拦下：{names}")
            L.append("    极端日全池模型外推，概率系统性偏高，不能当买点。")
        L.append("  明天不用挂单。")
        L.extend(_paper_line(paper, last))
        return L
    L.append(f"  触发 {len(tr)} 只：")
    for _, r in tr.iterrows():
        L.append(f"    {r['代码']} {str(r['名称'])[:6]}   P {r['P'] * 100:.0f}%   "
                 f"预期开盘 {r['pred_gap']:+.1f}%")
        if pd.notna(r.get("竞价上限")) and pd.notna(r.get("收盘价")):
            L.append(f"      9:15–9:20 挂限价买单 {r['竞价上限']:.2f}"
                     f"（= 数据日收盘 {r['收盘价']:.2f} ×1.03）"
                     f"；开盘价高于它就不成交，必须撤单")
    if len(ext):
        names = "、".join(f"{r['代码']} {str(r['名称'])[:4]}"
                         f"（P {r['P'] * 100:.0f}%）" for _, r in ext.iterrows())
        L.append(f"  ⚠ 另有 {len(ext)} 只满足阈值但被极端日规则拦下，不要挂：{names}")
    L.append("  【要盯盘，不是自动执行】9:25 未成交的委托不会自动撤销，会留在盘口进 9:30 连续竞价：")
    L.append("    · 9:15–9:20 可挂可撤：参考价超过上面价格，立刻撤")
    L.append("    · 9:20–9:25 不可撤单，挂进去就锁死，只能等 9:25 撮合")
    L.append("    · 9:25–9:30 出开盘价后仍可撤：没成交的必须在这 5 分钟里撤掉")
    L.append("    留到 9:30 的后果：高开回落的票会在下跌途中被动成交，")
    L.append("    而回测的「开盘>3% 就放弃」把这类成交全排除了——实盘会多做一批最差的交易。")
    L.append("  卖出：T+2 开盘集合竞价挂单。")
    L.extend(_paper_line(paper, last))
    return L


def render_trade_block(tr: pd.DataFrame) -> list[str]:
    """每日卡片里的买点段。触发几只写几只，没结算的写「待回填」。"""
    L = ["**买点触发**　P≥60% 且预期开盘≤0 · 实际开盘≤3% 才买"
         "（挂单价 = 数据日收盘 ×1.03，同时是撤单线）· T+1 开盘买、T+2 开盘卖"
         " · **9:25 未成交的要在 9:25–9:30 之间撤单**，别留到连续竞价"
         f" · 收益已扣 {COST_PCT}% 双边成本", ""]
    L.append("| 代码 | 名称 | P(涨停) | 预期开盘 | 挂单价 | 实际开盘 | 结果 |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in tr.iterrows():
        gap = r.get("gap")
        gap_s = f"{gap:+.1f}%" if pd.notna(gap) else "—"
        up = r.get("竞价上限")
        up_s = f"{up:.2f}" if pd.notna(up) else "—"
        st = r["状态"]
        if st == "已买":
            res = f"**{r['收益']:+.1f}%**"
        elif st == "不买":
            res = "开盘超 3%，放弃"
        elif st == "停牌":
            res = "停牌，买不到"
        elif st == "缺数据":
            res = "日线未更新，算不出"
        elif st == "除权缺因子":
            res = "除权未调整前收，不计"
        elif st == "极端日":
            res = "极端日，全池外推不买"
        else:
            res = "待 T+2 回填"
        L.append(f"| {r['代码']} | {str(r['名称'])[:6]} | {r['P'] * 100:.0f}% | "
                 f"{r['pred_gap']:+.1f}% | {up_s} | {gap_s} | {res} |")
    L.append("")
    return L


def write_markdown(allm: pd.DataFrame, path: Path, top: int = 5,
                   max_days: int = 30,
                   trades: pd.DataFrame | None = None,
                   paper: pd.DataFrame | None = None) -> None:
    """生成 Daily Situation.md：每天一节，最新的一天在最上面。

    **日期用预测目标日（T+1），不是上榜日（T）** —— 回看时不用自己加一天。
    每节里再注明数据日，方便对原始记录。

    给人看的，不是给程序看的。所以每节只列 Top N，把「当时的预测」
    和「事后真实」并排放，一眼能看出中没中。
    补跑的日子也必须出现 —— 标一个「补跑」，用来区分两条路径，
    而不是暗示它比真落盘低一等。

    买点（P>=60% 且 pred_gap<=0）单独一段：触发就写出来，T+2 之后
    自动补上实际结果。没触发就不占版面。

    max_days 限制逐日明细的条数：补跑 200 多天时全展开会有几千行，
    反而不想看。更早的去 live_track_detail.csv 查。
    """
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    nxt, _ = trading_days()
    L: list[str] = ["# Daily Situation", ""]
    L.append("> 每天一条：**标题是预测目标日（T+1）**，也就是这一天该买什么、"
             "结果怎样。**最新的一天在最上面。**")
    L.append("> 由 `scripts/23_track_live.py` 生成，`daily.bat` 第 5 步会跑；"
             "补跑漏掉的日子也会自动出现，并标注「补跑」。")
    L.append(f"> 最后更新：{now}")
    L.append("")

    if not len(allm):
        L.append("_还没有任何预测记录。先跑一次 `16_daily_forecast.py`。_")
        path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
        return

    ev = allm[allm["y_limit"].notna()]
    n_day = ev["上榜日"].nunique()
    pend_day = allm[allm["y_limit"].isna()]["上榜日"].nunique()

    # 退出规则放在总览之前：每天打开先看到「还能不能按规则做」，
    # 而不是先看一堆命中率再自己判断。
    L.extend(render_stop_state(
        combine_states(stop_loss_state(trades), oos_stop_state())))

    # ---- 总览 ----
    L.append("## 总览")
    L.append("")
    L.append("| 项目 | 值 |")
    L.append("|---|---|")
    L.append(f"| 已评估 | {n_day} 个交易日 |")
    if n_day:
        d1 = per_day(ev)
        k1 = int(d1["Top1涨停"].sum())
        lo, hi = wilson(k1, n_day)
        L.append(f"| Top1 涨停率 | **{k1 / n_day * 100:.1f}%**（{k1}/{n_day}）"
                 f"　95%CI [{lo * 100:.0f}, {hi * 100:.0f}]"
                 f"｜回测 {BACKTEST['top1_limit'] * 100:.1f}% |")
        L.append(f"| Top3 涨停率 | {d1['Top3涨停率'].mean() * 100:.1f}%"
                 f"｜回测 {BACKTEST['top3_limit'] * 100:.1f}% |")
        L.append(f"| 当日基准率 | {d1['基准涨停率'].mean() * 100:.1f}%"
                 f"｜回测 {BACKTEST['pool_limit'] * 100:.1f}% |")
        L.append(f"| 跨日 AUC | {auc(ev['y_limit'], ev['p_limit_cal']):.4f}"
                 f"｜回测 {BACKTEST['auc_limit']:.4f} |")
        # 买点规则第一道门槛是 pred_gap<=0，它准不准直接影响候选池质量，
        # 所以单独摆一行，免得每次都要翻逐日表才知道这个数靠不靠谱。
        gq = gap_quality(ev)
        if gq:
            bias_s = (f"平均偏高 {gq['bias']:.1f}pp" if gq["bias"] >= 0
                      else f"平均偏低 {-gq['bias']:.1f}pp")
            L.append(f"| 预期开盘准度 | 相关 {gq['corr']:.2f} · "
                     f"MAE {gq['mae']:.1f}pp · {bias_s}"
                     f"（{gq['n']:,} 只） |")
            if "hit_neg" in gq:
                L.append(f"| 低开判断 | 预测 ≤0 时实际也 ≤0："
                         f"{gq['hit_neg'] * 100:.0f}%"
                         f"（基准 {gq['base_neg'] * 100:.0f}%，"
                         f"n={gq['n_pred_neg']:,}） |")
        if trades is not None and len(trades):
            done_t = trades[trades["状态"] == "已买"]
            n_trig = len(trades)
            if len(done_t):
                k = int((done_t["收益"] > 0).sum())
                L.append(f"| 买点策略 | 触发 {n_trig} 次 → 买到 {len(done_t)} 次，"
                         f"胜率 {k / len(done_t) * 100:.0f}%，"
                         f"均值 {done_t['收益'].mean():+.1f}%"
                         f"（旧买点规则在干净基线下仅零星触发，待阶段二/三重构） |")
            else:
                L.append(f"| 买点策略 | 触发 {n_trig} 次，尚无已结算样本 |")
        # 纸面组合：更严的阈值，只记录不下单。攒够样本再决定要不要换参数，
        # 现在换等于拿 2026 的数据再挑一次阈值，是二次过拟合。
        if paper is not None and len(paper):
            pb = paper[paper["状态"] == "已买"]
            if len(pb):
                L.append(f"| 纸面组合（70%/−1%） | 触发 {len(paper)} 次 → 买到 {len(pb)} 次，"
                         f"胜率 {(pb['收益'] > 0).mean() * 100:.0f}%，"
                         f"均值 {pb['收益'].mean():+.1f}%（仅记录，不下单） |")
            else:
                L.append(f"| 纸面组合（70%/−1%） | 触发 {len(paper)} 次，尚无已结算样本 |")
        if "backfilled" in ev.columns:
            bf = ev["backfilled"].fillna(0).astype(int)
            L.append(f"| 样本来源 | 真落盘 {ev.loc[bf == 0, '上榜日'].nunique()} 天"
                     f" / 补跑 {ev.loc[bf == 1, '上榜日'].nunique()} 天 |")
        if "代码版本" in ev.columns and ev["代码版本"].notna().any():
            vs = ev["代码版本"].dropna().astype(str).unique()
            L.append(f"| 特征代码版本 | "
                     f"{vs[0] if len(vs) == 1 else f'{len(vs)} 个（期间改过特征）'} |")
    if pend_day:
        L.append(f"| 待出结果 | {pend_day} 天 |")
    L.append("")
    if n_day:
        bf = (ev["backfilled"].fillna(0).astype(int)
              if "backfilled" in ev.columns else pd.Series(0, index=ev.index))
        n_real = ev.loc[bf == 0, "上榜日"].nunique()
        n_bf = ev.loc[bf == 1, "上榜日"].nunique()
        if n_bf and not n_real:
            # 补跑不是回测：这些日子全部在训练截止之后，模型没见过标签；
            # 特征也只回看历史（无 shift(-k)、无全表标准化、截面按当日分组）。
            # 与真落盘唯一的差别是特征用当前代码重算 —— 若期间改过特征或口径，
            # 这批补跑会偏乐观。如实标出来，但不笼统叫「回测」。
            cut = (str(ev["训练截止"].iloc[0]) if "训练截止" in ev.columns else "n/a")
            L.append(f"> 以下 {n_bf} 天全部是事后补跑。这些日子都在训练截止"
                     f"（{cut}）之后，模型没见过它们的标签，特征也只依赖"
                     "当日及以前的数据 —— **信息集上与真落盘等价**。")
            L.append("> 唯一的差别是特征由当前代码重算：若这段时间内改过特征或口径，"
                     "补跑会偏乐观，跨过代码变更的那部分请打折看。")
            L.append("")
        elif n_real < 20:
            L.append(f"> 真落盘只有 {n_real} 天，补跑 {n_bf} 天。"
                     "两条路径信息集相同，但真落盘样本还太少，暂时无法互相对照。")
            L.append("")
    if n_day < 20:
        L.append(f"> 已评估 {n_day} 天，**样本太少，任何命中率波动都在噪声里**。"
                 "要检出 15pp 的下滑需要 67 个交易日。")
        L.append("")

    # ---- 逐日，最新在上 ----
    days = sorted(allm["上榜日"].unique(), reverse=True)
    shown, hidden = days[:max_days], days[max_days:]
    if hidden:
        L.append(f"> 下面只展开最近 {len(shown)} 个交易日，"
                 f"更早的 {len(hidden)} 天见 `data/processed/live_track_detail.csv`。")
        L.append("")
    for d in shown:
        g = allm[allm["上榜日"] == d].sort_values("s_5pct", ascending=False)
        ts = pd.Timestamp(d)
        # 标题用预测目标日（T+1）：回看时不用自己加一天。
        # 数据日放进下面的 meta，方便对着原始记录查。
        tgt = nxt.get(ts)
        if tgt is None:            # 日历还没跟上（日线滞后），按工作日估一个有数的
            tgt = ts + pd.tseries.offsets.BDay(1)
        has = g["y_limit"].notna().any()
        L.append("---")
        L.append("")
        L.append(f"## {tgt.date()}（周{WEEK[tgt.weekday()]}）· "
                 + ("已评估" if has else "待出结果"))
        L.append("")

        meta = [f"数据日 {ts.date()}", f"候选 {len(g)} 只"]
        if "pool_mode" in g.columns and pd.notna(g["pool_mode"].iloc[0]):
            pm = str(g["pool_mode"].iloc[0])
            meta.append({"full": "全池", "core_only": "核心池",
                         "auto_fallback": "核心池（极端日回退）"}.get(pm, pm))
        if "extreme" in g.columns and int(g["extreme"].fillna(0).iloc[0]):
            meta.append("极端日")
        if "backfilled" in g.columns and int(g["backfilled"].fillna(0).iloc[0]):
            # 只标「补跑」两个字，不写「非当时预测」—— 顶部已说明补跑与真落盘
            # 信息集等价，逐日再强调一遍只会让人误以为这批数据低一等。
            meta.append("补跑")
        L.append("　·　".join(meta))
        L.append("")
        # 实际开盘（T+1 跳空）单独一列，和「预期开盘」并排放，方便逐日核对
        # pred_gap 准不准 —— 买点规则的第一道门槛就是它，偏差多少必须看得见。
        # 只有 2026-12-01 及之后的数据日才带这一列，更早的节保持原样。
        show_open = ts >= ACTUAL_OPEN_FROM
        if show_open:
            L.append("| # | 代码 | 名称 | P(涨停) | P(≥5%) | 预期开盘 | 实际开盘 | 实际涨幅 |")
            L.append("|---|---|---|---|---|---|---|---|")
        else:
            L.append("| # | 代码 | 名称 | P(涨停) | P(≥5%) | 预期开盘 | 实际 |")
            L.append("|---|---|---|---|---|---|---|")
        for i, (_, r) in enumerate(g.head(top).iterrows(), 1):
            nm = str(r.get("名称", ""))[:6]
            if pd.isna(r.get("y_limit")):
                real = "—"
            elif int(r["y_limit"]) == 1:
                real = f"**涨停 {r['ret_t1']:+.1f}%**"
            else:
                real = f"{r['ret_t1']:+.1f}%"
            gap = r.get("pred_gap", np.nan)
            gap_s = "—" if pd.isna(gap) else f"{gap:+.1f}%"
            if show_open:
                ao = r.get("gap", np.nan)      # dataset 的 gap = T+1 实际开盘涨幅
                ao_s = "—" if pd.isna(ao) else f"{ao:+.1f}%"
                L.append(f"| {i} | {r['代码']} | {nm} | {r['p_limit_cal'] * 100:.0f}% "
                         f"| {r['p_5pct_cal'] * 100:.0f}% | {gap_s} | {ao_s} | {real} |")
            else:
                L.append(f"| {i} | {r['代码']} | {nm} | {r['p_limit_cal'] * 100:.0f}% "
                         f"| {r['p_5pct_cal'] * 100:.0f}% | {gap_s} | {real} |")
        if len(g) > top:
            L.append("")
            L.append(f"（其余 {len(g) - top} 只未列出，完整明细见 `live_track_detail.csv`）")
        L.append("")

        t1 = g.iloc[0]
        if pd.isna(t1["y_limit"]):
            L.append("**待出结果** —— 下一交易日收盘后再跑一次 `daily.bat` 就会填上。")
        else:
            hit = "命中" if int(t1["y_limit"]) == 1 else "未中"
            L.append(f"**Top1 {hit}**：{t1.get('名称', '')}　预测 "
                     f"{t1['p_limit_cal'] * 100:.0f}% → 实际 {t1['ret_t1']:+.1f}%"
                     f"　·　Top3 涨停 {int(g.head(3)['y_limit'].sum())}/3"
                     f"　·　当日 {len(g)} 只里 {int(g['y_limit'].sum())} 只涨停")
        L.append("")

        # 买点段：只有触发了才占版面，没触发就什么都不写
        if trades is not None and len(trades):
            tr = trades[trades["上榜日"] == ts]
            if len(tr):
                L.extend(render_trade_block(tr))

    L.append("---")
    L.append("")
    L.append(f"_由 `scripts/23_track_live.py` 自动生成于 {now}。"
             "原始明细：`data/processed/live_track_detail.csv`_")
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-extreme", action="store_true",
                    help="剔除极端日（全池外推被判定的那些天）")
    args = ap.parse_args()

    done, allm, log = load(args.exclude_extreme)
    # 顺手把已经出来的实际结果写回存档，以后对账不再依赖数据集是否还在
    sync_outcomes(allm, log)
    trades = find_trades(allm)
    # 纸面组合的阈值更严，候选必然是主策略的子集 —— 直接在结果上过滤，
    # 不必再扫一遍存档、重读一遍日线。极端日同样排除（概率不可信）。
    paper = (trades[(trades["P"] >= PAPER_P) & (trades["pred_gap"] <= PAPER_GAP)
                    & (trades["状态"] != "极端日")]
             if len(trades) else trades)
    log.insert(0, "=== 实盘跟踪：存档预测 vs 事后实际 ===")

    if not len(done):
        log.append("\n还没有可评估的交易日。等下一交易日收盘、跑完 21→03→05 之后再来看。")
        write_markdown(allm, MD, trades=trades, paper=paper)
        log.append(f"人读版已更新 → {MD}")
        text = "\n".join(log)
        OUT.write_text(text, encoding="utf-8", newline="\n")
        print(text)
        return

    day = per_day(done)
    day.to_csv(DETAIL, index=False, encoding="utf-8-sig")

    n_day = len(day)
    log.append(f"\n=== A 逐日（按 s_5pct 排序，共 {n_day} 天）===")
    show = day.copy()
    for c in ("基准涨停率", "Top1预测涨停", "Top1预测5pct", "Top3涨停率", "Top3_5pct率"):
        show[c] = (show[c] * 100).round(1)
    show["上榜日"] = show["上榜日"].dt.strftime("%m-%d")
    log.append(show[["上榜日", "候选数", "基准涨停率", "Top1代码", "Top1名称",
                     "Top1预测涨停", "Top1涨停", "Top1次日涨幅", "Top3涨停率",
                     "极端日"]].to_string(index=False))

    # ---- B 汇总 ----
    k1 = int(day["Top1涨停"].sum())
    k1_5 = int(day["Top1_5pct"].sum())
    lo1, hi1 = wilson(k1, n_day)
    t3 = day["Top3涨停率"].mean()
    # 分母是天数的话样本量少算 3 倍、区间偏宽（保守方向，不会误导，但没必要）。
    # 用真实命中数 / 真实观测数：候选不足 3 只的日子也自动是 d 对的。
    t3_lo, t3_hi = wilson(int(day["Top3命中"].sum()), int(day["Top3样本"].sum()))

    log.append(f"\n=== B 汇总（{n_day} 个交易日）===")
    log.append(f"  Top1 涨停率   {k1/n_day*100:5.1f}%  95%CI [{lo1*100:.1f}, {hi1*100:.1f}]"
               f"  | 回测 {BACKTEST['top1_limit']*100:.1f}%")
    log.append(f"  Top1 ≥5%率    {k1_5/n_day*100:5.1f}%"
               f"  | 回测 {BACKTEST['top1_5pct']*100:.1f}%")
    log.append(f"  Top3 涨停率   {t3*100:5.1f}%  95%CI [{t3_lo*100:.1f}, {t3_hi*100:.1f}]"
               f"  | 回测 {BACKTEST['top3_limit']*100:.1f}%（逐日平均口径，与回测的笔数口径略有差异）")
    log.append(f"  当日基准率    {day['基准涨停率'].mean()*100:5.1f}%"
               f"  | 回测全池 {BACKTEST['pool_limit']*100:.1f}%")
    log.append(f"  Top1 次日均涨 {day['Top1次日涨幅'].mean():+5.2f}%")

    # 两条 AUC 用不同分数，各自对标同口径的基准：
    #   涨停 → p_limit_cal（校准后的绝对概率，跨日可比）
    #   ≥5%  → s_5pct（LambdaRank 组内相对分，跨日尺度会漂移，只能自比自己）
    # 以前涨停那条也用 s_5pct 算，于是「0.7659 vs 回测 0.7335」既低估了自己，
    # 又在拿两种分数对比 —— 数字能看，意思看不懂。
    a_lim = auc(done["y_limit"], done["p_limit_cal"])
    a_5 = auc(done["y_5pct"], done["s_5pct"])
    log.append(f"\n  跨日汇总 AUC（把所有天的样本堆起来算，样本 {len(done):,} 条）：")
    log.append(f"    P(涨停)   {a_lim:.4f}  | 回测 {BACKTEST['auc_limit']:.4f}"
               f"　（都用 p_limit_cal，绝对概率口径）")
    log.append(f"    P(≥5%)    {a_5:.4f}  | 回测 {BACKTEST['auc_5pct']:.4f}"
               f"　（都用 s_5pct，组内排序分口径，不能和上面横比）")
    log.append("    AUC 是这里最灵敏的指标：每天 30 只 × 20 天就有 600 个观测，")
    log.append("    比只看 Top1（每天 1 个观测）能早得多地发现排序变差。")

    # ---- B2 样本来源：真落盘 vs 事后补跑 ----
    # 补跑与真落盘在信息集上等价：同样的训练截止、同样只用当日及以前的特征。
    # 真正的风险只有一个 —— 补跑时特征代码已经不是当天那一版。
    # 所以这一段是「同一段行情下两条路径给不给同样的结论」：对得上说明补跑可信，
    # 差很多说明期间改过口径，或者引入过未来函数。
    if "backfilled" in done.columns:
        bf = done["backfilled"].fillna(0).astype(int)
        n_real = done.loc[bf == 0, "上榜日"].nunique()
        n_bf = done.loc[bf == 1, "上榜日"].nunique()
        log.append(f"\n=== B2 样本来源 ===")
        log.append(f"  真落盘 {n_real} 天 / 事后补跑 {n_bf} 天")
        if n_real and n_bf:
            for tag, mask in (("真落盘", bf == 0), ("补跑  ", bf == 1)):
                sub = done[mask]
                d2 = per_day(sub)
                log.append(f"    {tag}: Top1 涨停 {d2['Top1涨停'].mean()*100:5.1f}% "
                           f"（{len(d2)} 天）| AUC {auc(sub['y_limit'], sub['s_5pct']):.4f}")
            if n_real < 20:
                log.append(f"    真落盘只有 {n_real} 天，还够不上做对照。")
                log.append("    攒到 20 天以上，才能验证两条路径是否一致。")
            else:
                log.append("    两者接近 → 补跑与真落盘一致，可以合并统计；")
                log.append("    差很多 → 期间改过特征或口径，补跑这批要单独看。")
        elif n_bf and not n_real:
            log.append("  当前全部是补跑样本：都在训练截止之后，属于真样本外，")
            log.append("  信息集与真落盘一致（同样只用当日及以前的数据）。")
            log.append("  注意特征是当前代码重算的，期间若改过特征或口径，")
            log.append("  这批数字会偏乐观。")

    # ---- B3 代码版本：补跑有没有跨过特征修改 ----
    # 这是「补跑 vs 真落盘」唯一剩下的差别，所以直接量化出来：
    # 全程一个版本 → 两条路径没有代码差异；多个版本 → 跨版本那批要单独看。
    if "代码版本" in done.columns and done["代码版本"].notna().any():
        by_v = (done.dropna(subset=["代码版本"])
                    .groupby("代码版本")["上榜日"]
                    .agg(d0="min", d1="max", n="nunique")
                    .sort_values("d0"))
        log.append("\n=== B3 代码版本 ===")
        if len(by_v) == 1:
            log.append(f"  全程一个版本：{by_v.index[0]}")
            log.append("  补跑与真落盘没有代码差异 —— 这批结果可以当作同一条路径的样本用。")
        else:
            log.append(f"  用过 {len(by_v)} 个版本（说明期间改过特征或口径）：")
            for v, r in by_v.iterrows():
                log.append(f"    {str(v):<16} {r['d0'].date()} ~ {r['d1'].date()}"
                           f"  {int(r['n']):>4} 天")
            log.append("    跨版本的结果不能直接合并比：特征定义不同，分数不可比。")
        n_na = int(done["代码版本"].isna().sum())
        if n_na:
            log.append(f"    另有 {n_na} 行没有版本记录 —— 存档加这一列之前生成的，"
                       "来路只能靠当时的改动日志追。")

    # ---- B4 预期开盘准度 ----
    gq = gap_quality(done)
    if gq:
        log.append("\n=== B4 预期开盘准度（pred_gap vs 实际开盘）===")
        log.append(f"  样本 {gq['n']:,} 只")
        log.append(f"  相关 {gq['corr']:.3f}   MAE {gq['mae']:.2f}pp"
                   f"   平均偏差 {gq['bias']:+.2f}pp（正数=预测偏高）")
        log.append(f"  符号命中 {gq['dir'] * 100:.1f}%"
                   "（预测与实际同正或同负的比例，50% 等于瞎猜）")
        if "hit_neg" in gq:
            log.append(f"  预测 ≤0 的 {gq['n_pred_neg']:,} 只里，实际也 ≤0 的占 "
                       f"{gq['hit_neg'] * 100:.1f}%")
            log.append(f"  全样本实际 ≤0 占 {gq['base_neg'] * 100:.1f}%"
                       "（这是不看预测也能达到的基准，超出部分才是 pred_gap 的贡献）")
        log.append("  按预测分档看实际开盘：")
        for lab, nb, mu, med in gq["buckets"]:
            log.append(f"    预测 {lab:<8}{nb:>6} 只   实际均值 {mu:+6.2f}%   "
                       f"中位 {med:+6.2f}%")

    # ---- C 校准 ----
    log.append("\n=== C 校准：说 60% 的那批，实际是多少 ===")
    log.append("P(涨停)")
    log.append(calibrate_table(done, "p_limit_cal", "y_limit").to_string())
    log.append("\nP(≥5%)")
    log.append(calibrate_table(done, "p_5pct_cal", "y_5pct").to_string())
    brier = float(np.mean((done["p_limit_cal"] - done["y_limit"]) ** 2))
    base = float(done["y_limit"].mean())
    brier_base = float(np.mean((base - done["y_limit"]) ** 2))
    log.append(f"\nBrier {brier:.4f}（把全池基准率 {base*100:.1f}% 当常数猜是 {brier_base:.4f}）")
    if brier < brier_base:
        log.append(f"  优于基准 {(brier_base - brier) / brier_base * 100:.1f}%，"
                   "概率里确实有信息量（Brier 越小越好）。")
    else:
        log.append("  **比基准还差** → 概率不如直接报历史基准率，别当频率用。")

    # ---- D 能不能下结论 ----
    log.append("\n=== D 现在能不能说「模型坏了」 ===")
    need15 = days_needed(0.15, BACKTEST["top1_limit"])
    need10 = days_needed(0.10, BACKTEST["top1_limit"])
    log.append(f"  每天只有 1 个 Top1 观测，样本极慢：")
    # 这里的 59.8% 是回测基准，不是当前观测值 —— 写成区间免得被误读成「已经掉了」
    b1 = BACKTEST["top1_limit"]
    log.append(f"    要检出 15pp 的下滑（从 {b1*100:.1f}% 掉到 {(b1-0.15)*100:.1f}%）"
               f"需要 {need15} 个交易日")
    log.append(f"    要检出 10pp 的下滑（从 {b1*100:.1f}% 掉到 {(b1-0.10)*100:.1f}%）"
               f"需要 {need10} 个交易日")
    log.append(f"  已积累 {n_day} 天，当前能检出的最小下滑 {mde(n_day, BACKTEST['top1_limit'])*100:.1f}pp")
    if n_day < 30:
        log.append("  判读：现在任何 Top1 命中率的波动都在噪声里，**不要据此停用模型**。")
        log.append("  这阶段只做一件事：确认没有硬故障（数据没补上、预测全是极端值、")
        log.append("  候选数长期为 0），性能好坏先不下结论。")
    else:
        log.append("  判读：样本到 30 天以上，可以开始看趋势，但结论仍偏弱。"
                   "优先看 AUC 和校准，不要只盯 Top1。")

    # ---- E 极端日 ----
    if "极端日" in day and day["极端日"].sum():
        n_ex = int(day["极端日"].sum())
        log.append(f"\n=== E 极端日 ===")
        log.append(f"  {n_ex}/{n_day} 天触发过极端日回退。这些天的全池概率是外推值，")
        log.append(f"  算性能时建议用 --exclude-extreme 单独看一遍。")
        sub = day[day["极端日"] == 1]
        log.append(f"  极端日 Top1 涨停率 {sub['Top1涨停'].mean()*100:.1f}%"
                   f" vs 正常日 {day[day['极端日']==0]['Top1涨停'].mean()*100 if n_ex<n_day else float('nan'):.1f}%")

    # ---- F 明日怎么做 ----
    log.extend(tomorrow_hint(trades, allm, paper))

    write_markdown(allm, MD, trades=trades, paper=paper)
    log.append(f"\n明细已存 → {DETAIL}")
    log.append(f"人读版已更新 → {MD}")
    text = "\n".join(log)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
