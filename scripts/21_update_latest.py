"""Step 21: 把原始数据补齐到最新交易日（增量、幂等、不动历史行）。

为什么需要这个脚本
  01~10 都是"整表重建 + 文件已存在就跳过"的断点续传设计。补历史时很省事，
  但每天增量会集体失效：
    01_fetch_lhb.py        2026 年的 parquet 已存在 → 整个年份跳过，新上榜日永远进不来
    04b_fetch_daily_sina   END 硬编码 → 新日期被截断
    02_fetch_minute.py     分钟线文件已存在 → 跳过，新的 bar 进不来
    10_build_seal_features 全量重算 3125 只，为了 38 只票付全量代价

  本脚本只做「增量追加」：读现有文件 → 只取比它更新的行 → append。
  历史行一个字节都不动，所以不会因为重跑把已有数据洗掉。

用法
  ./.venv/Scripts/python.exe scripts/21_update_latest.py
  ./.venv/Scripts/python.exe scripts/21_update_latest.py --days 3        # 只回溯 3 个自然日
  ./.venv/Scripts/python.exe scripts/21_update_latest.py --skip-minute   # 只要日线（快速试跑）

幂等：跑第二遍时四个步骤都会报「无需更新」。
"""
import argparse
import sys
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
LHB_DIR = RAW / "lhb"
LHB_MB = LHB_DIR / "lhb_main_board.parquet"
DAILY = RAW / "daily"
MINUTE = RAW / "minute"
PROC = ROOT / "data" / "processed"
SEAL = PROC / "seal_features.parquet"
HIST = PROC / "forecast_history.parquet"
V2_TRACK = PROC / "v2_live_tracking.parquet"

# 买点规则的前半段（与 23_track_live 保持一致）：P(涨停)>=60% 且预期开盘<=0。
# 这些票需要 T+1/T+2 的日线来结算收益，但它们往往只上榜一天、早就掉出
# backfill 窗口，不单独并进来就永远算不出 T+2。
TRADE_P = 0.60
TRADE_GAP = 0.0

MINUTE_FIELDS = "date,time,open,high,low,close,volume,amount"
SLEEP_SINA = 0.45
PAD_DAYS = 7          # 新股没有分钟线时，按上榜日 ±7 天拉
MINUTE_TIMEOUT = 25   # 单次分钟线拉取的硬超时（秒）
MINUTE_RETRY = 5      # 单只票最多重试几次
MAX_MINUTE_WINDOWS = 8  # 单只票一轮最多补几段（上榜次数极多的票会拆出几十段）
MINUTE_LOOKBACK_DAYS = 90  # 已有文件时只补最近这么多天内的缺口，不回头补几年
BS_SESSION_TIMEOUT = 10  # login / logout 的硬超时：坏连接上这两个调用会永久阻塞


def minute_windows(dates: list[str], have: set[str], today: str,
                   exists: bool) -> tuple[list[tuple[str, str]], int]:
    """把「这只票缺哪些上榜日」拆成要请求的时间段，返回 (窗口, 被砍掉的段数)。

    只补「上榜日里文件还没有的那几天」，各前后 ±PAD_DAYS —— **不能**写成
    「从文件最后一天一直拉到今天」。

    反例（2026-12-02 晚上真实踩到）：000544 的分钟线停在 2022-07-15，2026-12-02
    又上榜了一次。按「到 today」算，那段是 4 年半、5 万多根 5 分钟线，baostock 直接回

        Error -5 while decompressing data: incomplete or truncated stream

    25 秒硬超时后进重试，而重试路径里的 `bs.logout()` 又卡在这条坏连接上不返回，
    于是「重试」变成「整晚不动」，连最后的报告都打不出来 —— daily.bat 连挂三次。

    `exists=True`（已有文件）时只看最近 MINUTE_LOOKBACK_DAYS 内的缺口：一只 2020 年
    上过榜、2026 年又上来的票否则会拆出十几段跨年窗口，逐段去补 2020 年的分钟线，
    既慢又没意义（那几年的封板特征本来就大面积缺失，见 02_fetch_minute 的说明）。
    `exists=False`（从零建）时按全部上榜日补，保证重建出来的库是完整的。
    """
    if exists:
        floor = (pd.Timestamp(today)
                 - pd.Timedelta(days=MINUTE_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        missing = [d for d in dates if d not in have and d >= floor]
    else:
        missing = list(dates)

    wins: list[tuple[str, str]] = []
    for d in missing:
        dt = pd.to_datetime(d)
        s = (dt - timedelta(days=PAD_DAYS)).strftime("%Y-%m-%d")
        e = (dt + timedelta(days=PAD_DAYS)).strftime("%Y-%m-%d")
        if e > today:
            e = today
        if s > today:
            continue
        # 只在真重叠时合并（严格小于，不留 1 天的余量）。
        # 留余量会把「每 14 天上一次榜」的票一段段串起来 —— 一年下来合成一个
        # 350 天的巨大窗口，又回到大查询超时的老路上。
        if wins and pd.to_datetime(s) < pd.to_datetime(wins[-1][1]):
            wins[-1] = (wins[-1][0], max(wins[-1][1], e))
        else:
            wins.append((s, e))

    dropped = 0
    if len(wins) > MAX_MINUTE_WINDOWS:
        dropped = len(wins) - MAX_MINUTE_WINDOWS
        wins = wins[-MAX_MINUTE_WINDOWS:]
    return wins, dropped


def run_with_timeout(fn, timeout: float):
    """在 daemon 线程里跑 fn，超时返回 (None, 'timeout')。

    baostock 会偶发挂起：连接建着、服务端不回数据，query 和 rs.next() 都可能
    永远不返回（实测 2026-12-01 卡在 sh.605580 上五分钟没有任何动静，CPU 也不动）。
    标准库没有可中断的同步调用，只能用线程兜住；daemon=True 保证挂住的线程
    不会阻止进程退出。
    """
    box: dict = {}

    def _run() -> None:
        try:
            box["v"] = fn()
        except Exception as exc:      # noqa: BLE001 —— 任何异常都当失败，交给重试
            box["e"] = exc

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        return None, "timeout"
    if "e" in box:
        return None, repr(box["e"])
    return box.get("v"), None


# ---------------------------------------------------------------- 基础工具
def is_main_board(code: str) -> bool:
    return str(code).startswith(("600", "601", "603", "605", "000", "001", "002"))


def reason_type(r: str) -> str:
    """与 01_fetch_lhb.py 里的规则逐条对齐。改这里必须同步改那边。"""
    r = str(r)
    if "7%" in r and "涨幅" in r:
        return "涨幅偏离7"
    if "20%" in r and "涨幅" in r:
        return "涨幅偏离20"
    if "换手率" in r:
        return "换手率20"
    if "振幅" in r:
        return "振幅"
    if "跌幅" in r:
        return "跌幅偏离"
    return "其他"


def sina_code(code: str) -> str:
    return ("sh" if code.startswith("6") else "sz") + code


def bs_code(code: str) -> str:
    return ("sh." if code.startswith("6") else "sz.") + code


# ---------------------------------------------------------------- A 龙虎榜
def trade_needs(all_days: list[str], lookback: int = 130) -> tuple[set[str], list[str]]:
    """最近触发买点的股票（含 V1 买点与 V2 未结算追踪标的），以及它们的日线还要补到哪一天（T+2/T+3）。

    T+2 用上榜日序列往后数两天。序列末尾（T+2 还没发生）就跳过 ——
    否则 target_end 会被推到未来，逼着每只票都白发一次请求。

    lookback 默认 130 个交易日（约半年）：这样「半年才跑一次」时，中间每一天
    的买点都能追溯回来。买点一年才四五十笔，130 天最多挑出三四十只，
    多花十几秒，换来的是漏跑多久都不会丢结算。
    """
    codes: set[str] = set()
    days: list[str] = []
    pos = {d: i for i, d in enumerate(all_days)}
    recent_days = set(all_days[-lookback:])

    if HIST.exists():
        try:
            h = pd.read_parquet(HIST, columns=["代码", "上榜日", "p_limit_cal", "pred_gap"])
            h["上榜日"] = pd.to_datetime(h["上榜日"]).dt.strftime("%Y-%m-%d")
            h = h[h["上榜日"].isin(recent_days)]
            bt = h[(h["p_limit_cal"] >= TRADE_P) & (h["pred_gap"] <= TRADE_GAP)]
            if len(bt):
                codes |= set(bt["代码"].astype(str).str.zfill(6))
                for t in bt["上榜日"].unique():
                    i = pos.get(t)
                    if i is not None and i + 2 < len(all_days):
                        days.append(all_days[i + 2])
        except Exception:
            pass

    if V2_TRACK.exists():
        try:
            vt = pd.read_parquet(V2_TRACK, columns=["代码", "上榜日", "is_settled"])
            vt["上榜日"] = pd.to_datetime(vt["上榜日"]).dt.strftime("%Y-%m-%d")
            unsettled = vt[(~vt["is_settled"].astype(bool)) & vt["上榜日"].isin(recent_days)]
            if len(unsettled):
                codes |= set(unsettled["代码"].astype(str).str.zfill(6))
                for t in unsettled["上榜日"].unique():
                    i = pos.get(t)
                    if i is not None:
                        target_i = min(i + 3, len(all_days) - 1)
                        if target_i > i:
                            days.append(all_days[target_i])
        except Exception:
            pass

    return codes, sorted(set(days))


LHB_KEY = ["代码", "上榜日", "上榜原因"]
# 东财的行号，每次拉取都从 1 重新编，没有语义。重拉时不能拿它覆盖旧值，
# 否则同一行只是被重拉一次，编号就变了 —— 实测会让 215 行的 序号 无意义地变动。
LHB_ID_COLS = ["序号"]


def merge_lhb(old: pd.DataFrame, new: pd.DataFrame,
              key: list[str] | None = None) -> pd.DataFrame:
    """合并「已有主表」与「本次拉回的行」：新值优先，旧值兜底。

    为什么不能只用 `drop_duplicates(keep="first")`
        concat 是 old 在前、new 在后，keep="first" 就永远留 old。而 old 里
        「上榜后1日/2日/5日/10日」正是 NaN —— 当天拉数据时 T+1 还没发生。
        东财第二天把值补上了，重拉回来又被丢掉，于是**每天新增的那一天永久是 NaN**，
        直到有人全量重拉。实测：11-26 及以前 100% 有值，11-27 / 11-30 / 12-01 全 0%。

    为什么也不能 `keep="last"`
        方向反过来。新行里「上榜后10日」还没发生（NaN），会盖掉旧行已有的值。
        「新行更全」和「旧行更全」同时成立，取决于哪一列 —— 只能逐列取非空。

    所以按 key 对齐后 combine_first：新行的非空值优先，空的地方退回旧行。
    old 独有的 key 原样保留（历史行不会被删），列顺序也保持 old 的顺序。
    `序号` 例外，永远以旧值为准（见 LHB_ID_COLS）。

    **行序必须还原成 old 的顺序**，这不是洁癖：
        `_collapse_duplicates` 用 `drop_duplicates([代码, 上榜日])`，同股同日多个上榜原因时
        留下**行序第一条**。combine_first 会把索引按字典序重排，等于换了留下的那一条，
        净买额、序号、上榜原因跟着换 —— 实测 1,339 个交易日的 f_mkt_net_sum 全部漂移，
        整个特征表与模型训练时不再可比。所以最后按 old 的 key 顺序 reindex 回来。
    """
    key = list(LHB_KEY if key is None else key)
    if not len(new):
        return old
    if not len(old):
        return new.sort_values("上榜日", kind="mergesort").reset_index(drop=True)
    # combine_first 要求索引唯一，重复键会直接抛 "cannot reindex from duplicate labels"
    o = old.drop_duplicates(subset=key, keep="first").set_index(key)
    n = new.drop_duplicates(subset=key, keep="last").set_index(key)
    out = n.combine_first(o)

    for c in LHB_ID_COLS:
        if c in o.columns and c in out.columns:
            out[c] = o[c].reindex(out.index).fillna(out[c])

    # 顺序：old 原序在前，new 独有的行追加在末尾 —— 与 concat([old, new]) 的顺序一致
    seen = set(o.index)
    order = list(o.index) + [ix for ix in n.index if ix not in seen]
    out = out.reindex(order).reset_index()

    if "上榜日" in out.columns:
        out = out.sort_values("上榜日", kind="mergesort").reset_index(drop=True)
    # 保持原文件列顺序，新出现的列追加在末尾，避免 parquet 布局天天变
    cols = list(old.columns) + [c for c in out.columns if c not in old.columns]
    return out[[c for c in cols if c in out.columns]]


def step_lhb(days: int, backfill: int,
             log: list) -> tuple[set[str], list[str], set[str]]:
    """返回 (上榜股票, 目标日期, 买点股票)，三样分开给。

    注意：返回的**不是**"本次新增的股票"。第一遍补完 11-27 之后，第二遍再跑
    "新增"就是空的，会导致后面几步全部跳过、断点续不上。所以目标永远是
    "主表最后 N 个交易日"，缺什么补什么。

    为什么买点股票要单独返回（不再并进 codes）：
        它们常常只上榜一天，下一轮就掉出 backfill 窗口，日线会停在上榜日之前，
        23 就算不出 T+1/T+2 收益 —— 所以**日线必须补**。
        但它们不需要分钟线：买点收益只用 T+1/T+2 的**开盘价**，那是日线字段；
        封板特征也只在预测当天有用。并进去的结果是每天给几十只没上榜的票
        白拉 baostock 分钟线（2026-12-01 实测多花约 4 分钟，且 baostock
        最容易在这步挂起）。
    """
    import akshare as ak

    old = pd.read_parquet(LHB_MB)
    old["上榜日"] = pd.to_datetime(old["上榜日"])
    old_max = old["上榜日"].max().date()
    # pandas 3.x 不允许 datetime64[s] 与 date 直接比较，统一成 Timestamp
    old_max_ts = pd.Timestamp(old_max)

    end = date.today()
    start = min(end - timedelta(days=days), old_max)   # 至少覆盖到已有最后一天的下一天
    log.append(f"\n[A] 龙虎榜：现有 {len(old):,} 条，最新 {old_max}；"
               f"拉取 {start} ~ {end}")

    try:
        new = ak.stock_lhb_detail_em(start_date=start.strftime("%Y%m%d"),
                                     end_date=end.strftime("%Y%m%d"))
    except Exception as e:
        log.append(f"  [!] 接口失败 {type(e).__name__}: {str(e)[:120]}")
        return set(), []

    if new is None or len(new) == 0:
        log.append("  [!] 返回空，可能不是交易日或数据未发布")
        return set(), []

    new = new.copy()
    new["代码"] = new["代码"].astype(str).str.zfill(6)
    new = new[new["代码"].map(is_main_board)]
    new = new[~new["上榜原因"].astype(str).str.contains("退市整理", na=False)]
    new["is_st"] = new["名称"].astype(str).str.contains("ST", case=False, na=False).astype(int)
    new["reason_type"] = new["上榜原因"].map(reason_type)
    new["上榜日"] = pd.to_datetime(new["上榜日"])

    if new.empty:
        log.append("  主板无新增上榜记录（最新已齐）")
        merged = old
        added = 0
    else:
        # 列对齐：主表可能有 new 没有的列，反之亦然
        before_n = len(old)
        merged = merge_lhb(old, new)
        added = len(merged) - before_n
        merged.to_parquet(LHB_MB, index=False)

        # 年度文件也同步一份，避免 01 脚本重跑时把新版覆盖回旧版。
        # 年份不写死（原来固定 lhb_2026.parquet，2027 年就静默不同步），
        # 且**按年份过滤后只合并本年份的行** —— 原来直接 concat 整个 new，
        # 跨年那几天（比如 12-30 拉 6 天自然日跨到 1 月）会把别的年份的行写进年度文件。
        for yr in sorted(new["上榜日"].dt.year.unique()):
            yfp = LHB_DIR / f"lhb_{yr}.parquet"
            ny = new[new["上榜日"].dt.year == yr]
            if not yfp.exists() or not len(ny):
                continue
            y = pd.read_parquet(yfp)
            y["代码"] = y["代码"].astype(str).str.zfill(6)
            y["上榜日"] = pd.to_datetime(y["上榜日"])
            y2 = merge_lhb(y, ny)
            y2.to_parquet(yfp, index=False)
            log.append(f"  lhb_{yr}.parquet 同步：{len(y):,} → {len(y2):,}")

        log.append(f"  实际新增 {added} 条（拉回 {len(new)} 条，"
                   f"与主表重复 {len(new) - added} 条）")
        if added:
            for d, n in new.groupby(new["上榜日"].dt.strftime("%Y-%m-%d")).size().items():
                hit = int((merged["上榜日"].dt.strftime("%Y-%m-%d") == d).sum())
                log.append(f"    {d}: 上榜 {hit} 条")

    # 回填目标 = 最近 backfill 个交易日 ∪ 本次新拉到的所有交易日。
    # 只取「最近 backfill 天」是不够的：漏跑 5 天再补时，中间 3 天的股票不会进
    # codes，日线和分钟线就停在上榜日之前，05 重建时那几天的样本会因缺 T 日
    # 数据被整行丢掉 —— 数据看着补上了，实际少了几天样本。
    merged["上榜日"] = pd.to_datetime(merged["上榜日"])
    all_days = sorted(merged["上榜日"].dt.strftime("%Y-%m-%d").unique())
    # new 是「拉回来的」，含大量重复；只有 old 里没有的日期才算真漏跑。
    old_days = set(old["上榜日"].dt.strftime("%Y-%m-%d").unique())
    new_days = sorted({d for d in new["上榜日"].dt.strftime("%Y-%m-%d").unique()
                       if d not in old_days}) if not new.empty else []
    target = sorted(set(all_days[-backfill:]) | set(new_days))
    if len(new_days) > backfill:
        log.append(f"  检测到漏跑：本次新增 {len(new_days)} 个交易日，"
                   f"回填范围由 {backfill} 天扩大到 {len(target)} 天")
    # 注意：merged["上榜日"] 是 datetime64，拿字符串 isin 永远匹配不上
    sub = merged[merged["上榜日"].dt.strftime("%Y-%m-%d").isin(target)]
    codes = set(sub["代码"].unique())
    log.append(f"  回填目标：{target}（{len(codes)} 只）")

    # 买点股票的日线要单独拉：它们常常只上榜一天，下一轮就掉出 backfill 窗口，
    # 导致 23 算不出 T+1/T+2 收益（实测 2026-11-26 那批 7 笔买点里有 4 笔缺数）。
    # 但它们只需要日线，不需要分钟线 —— 收益只用开盘价，封板特征只在预测当天有用。
    bt_codes, bt_days = trade_needs(all_days)
    if bt_codes:
        target = sorted(set(target) | set(bt_days))
        need = "/".join(bt_days) if bt_days else "T+2 未到，只补到最新"
        log.append(f"  买点补数（近半年窗口）：{len(bt_codes)} 只，日线补到 {need}")
    return codes, target, bt_codes


# ---------------------------------------------------------------- B 日线
def step_daily(codes: set[str], target_dates: list[str], log: list) -> set[str]:
    """只 append 比现有文件更新的日期，不重写历史。返回真正补到的股票。"""
    import akshare as ak

    if not codes:
        log.append("\n[B] 日线：无目标股票，跳过")
        return set()

    target_end = max(target_dates)
    updated, failed, no_new = set(), [], 0
    log.append(f"\n[B] 日线：待检查 {len(codes)} 只，目标补到 {target_end}")

    for i, code in enumerate(sorted(codes), 1):
        fp = DAILY / f"{code}.parquet"
        try:
            # 先看本地，已够新就不发请求（省掉整轮 0.45s/只）
            if fp.exists():
                old = pd.read_parquet(fp)
                if str(pd.to_datetime(old["date"]).max().date()) >= target_end:
                    no_new += 1
                    continue

            # 新浪接口偶发 ReadTimeout（实测 12 只里挂 3 只），一次失败就整只跳过
            # 太脆 —— 尤其买点补数只有十几只，挂一只就少一笔结算。退避重试两次。
            raw = None
            for _try in range(3):
                try:
                    raw = ak.stock_zh_a_hist_sina(symbol=sina_code(code))
                    break
                except Exception:
                    if _try == 2:
                        raise
                    time.sleep(1.5 * (_try + 1))
            if raw is None or len(raw) <= 30:
                failed.append(code)
                continue
            d = raw.copy()
            d["date"] = pd.to_datetime(d["date"])
            d = d.sort_values("date").reset_index(drop=True)
            for c in ("open", "high", "low", "close", "volume", "amount"):
                d[c] = pd.to_numeric(d[c], errors="coerce")
            # 新浪 volume 单位是「股」，东财是「手」，差 100 倍。必须换算成手。
            # 只做比值也不行：混源文件里「当日(股)/前5日均量(手)」会虚高 100 倍，
            # 量比直接变成 120，模型会误判成「放量 80 倍 = 必涨停」。
            d["volume"] = (d["volume"] / 100).round()
            d["preclose"] = d["close"].shift(1)
            d = d[d["preclose"].notna()]
            d["pct_chg"] = (d["close"] / d["preclose"] - 1) * 100
            d["chg"] = d["close"] - d["preclose"]
            d["amplitude"] = (d["high"] - d["low"]) / d["preclose"] * 100
            d["turn"] = pd.to_numeric(d.get("turnover"), errors="coerce") * 100
            d["float_cap"] = d["close"] * pd.to_numeric(d.get("outstanding_share"),
                                                        errors="coerce")
            d["code"] = code
            d["src"] = "sina"
            d["date"] = d["date"].dt.strftime("%Y-%m-%d")
            cols = ["code", "date", "open", "high", "low", "close", "preclose",
                    "volume", "amount", "amplitude", "pct_chg", "chg", "turn",
                    "float_cap", "src"]
            d = d[[c for c in cols if c in d.columns]]

            if fp.exists():
                old = pd.read_parquet(fp)
                last = str(pd.to_datetime(old["date"]).max().date())
                add = d[d["date"] > last]
                if add.empty:
                    no_new += 1
                    continue
                out = pd.concat([old, add], ignore_index=True, sort=False)
            else:
                out = d
            out.to_parquet(fp, index=False)
            updated.add(code)
        except Exception:
            failed.append(code)
        if i % 20 == 0:
            log.append(f"    ... {i}/{len(codes)}")
        time.sleep(SLEEP_SINA)

    log.append(f"  补到新日期 {len(updated)} 只 | 已是最新 {no_new} 只 | 失败 {len(failed)} 只")
    if failed:
        log.append(f"  失败清单（前 10）：{failed[:10]}")
    return updated


# ---------------------------------------------------------------- C 分钟线
def step_minute(codes: set[str], lhb_dates: list[str], log: list) -> set[str]:
    if not codes:
        log.append("\n[C] 分钟线：无目标股票，跳过")
        return set()

    import baostock as bs

    target_end = max(lhb_dates)
    # 本地已含目标日的直接跳过，避免重复请求
    todo = []
    for code in sorted(codes):
        fp = MINUTE / f"{bs_code(code)}.parquet"
        if fp.exists():
            try:
                cur = pd.read_parquet(fp, columns=["date"])
                if target_end in set(pd.to_datetime(cur["date"]).dt.strftime("%Y-%m-%d")):
                    continue
            except Exception:
                pass
        todo.append(code)
    if not todo:
        log.append(f"\n[C] 分钟线：{len(codes)} 只都已覆盖 {target_end}，跳过")
        return set(codes)

    log.append(f"\n[C] 分钟线：{len(codes)} 只中 {len(todo)} 只待补（目标 {target_end}）")

    lg, err = run_with_timeout(bs.login, BS_SESSION_TIMEOUT)
    if lg is None or lg.error_code != "0":
        why = err if lg is None else f"{lg.error_code} {lg.error_msg}"
        log.append(f"\n[C] [!] baostock 登录失败（{why}）")
        return set()

    old_lhb = pd.read_parquet(LHB_MB)
    old_lhb["上榜日"] = pd.to_datetime(old_lhb["上榜日"]).dt.strftime("%Y-%m-%d")
    updated, failed, skipped = set(), [], 0
    dead_streak = 0
    today = date.today().strftime("%Y-%m-%d")

    try:
        for i, code in enumerate(todo, 1):
            bcode = bs_code(code)
            fp = MINUTE / f"{bcode}.parquet"

            cur = pd.DataFrame()
            have: set[str] = set()
            if fp.exists():
                cur = pd.read_parquet(fp)
                cur["date"] = pd.to_datetime(cur["date"]).dt.strftime("%Y-%m-%d")
                have = set(cur["date"].unique())

            ds = sorted(old_lhb.loc[old_lhb["代码"] == code, "上榜日"].unique())
            if not ds:
                failed.append(code)
                continue

            wins, dropped = minute_windows(ds, have, today, exists=fp.exists())
            if not wins:
                # 近期上榜日都已覆盖。它之所以还留在 todo 里，是因为 target_end
                # 那天它根本没上榜，不是漏数据 —— 计进 skipped，别让报告看着像失败。
                skipped += 1
                continue
            if dropped:
                log.append(f"    {code} 缺口共 {len(wins) + dropped} 段，只补最近 "
                           f"{len(wins)} 段（其余下次再说）")
            windows = wins

            # 拉取加硬超时 + 重试：baostock 挂起时 query/next 会一直不返回，
            # 一整晚就废在这一只票上（2026-12-01 实测卡了 5 分钟 CPU 零增长）。
            def _pull(_bcode: str = bcode, _wins: list = list(windows)):
                out = []
                for s, e in _wins:
                    rs = bs.query_history_k_data_plus(
                        _bcode, MINUTE_FIELDS, s, e, "5", "3")
                    rows = []
                    while rs.error_code == "0" and rs.next():
                        rows.append(rs.get_row_data())
                    if rs.error_code != "0":
                        raise RuntimeError(f"{rs.error_code} {rs.error_msg}")
                    if rows:
                        out.append(pd.DataFrame(rows, columns=rs.fields))
                    time.sleep(0.2)
                return out

            frames, err = None, None
            for attempt in range(MINUTE_RETRY):
                frames, err = run_with_timeout(_pull, MINUTE_TIMEOUT)
                if err is None:
                    break
                # 挂住的查询可能还攥着连接，先断开重建再试
                # 挂住的查询可能还攥着连接，先断开重建再试。
                # 这两个调用本身也会卡死 —— 2026-12-02 实测：超时后的 bs.logout()
                # 在坏连接上永不返回，于是「重试」变成了「整晚不动」，连最后的
                # 报告都打不出来。所以它们同样要套硬超时。
                run_with_timeout(bs.logout, BS_SESSION_TIMEOUT)
                run_with_timeout(bs.login, BS_SESSION_TIMEOUT)
                time.sleep(1.0 * (attempt + 1))

            if err is not None:
                log.append(f"    {code} 拉取失败 {MINUTE_RETRY} 次：{err}")
                failed.append(code)
                dead_streak += 1
                if dead_streak >= 3:
                    log.append(f"  [!] 连续 {dead_streak} 只拉不到，"
                               "baostock 疑似不可用，先停下，稍后重跑会接着补")
                    break
                continue
            dead_streak = 0
            if not frames:
                failed.append(code)
                continue

            add = pd.concat(frames, ignore_index=True)
            # baostock 返回的全是字符串，不转数值的话与旧文件（float）拼接会变成
            # object 列，pyarrow 直接拒绝写入
            for c in ("open", "high", "low", "close", "volume", "amount"):
                add[c] = pd.to_numeric(add[c], errors="coerce")
            add["date"] = pd.to_datetime(add["date"]).dt.strftime("%Y-%m-%d")
            add["code"] = bcode
            out = pd.concat([cur, add], ignore_index=True) if len(cur) else add
            if "code" in out.columns:
                out["code"] = out["code"].fillna(bcode)
            else:
                out["code"] = bcode
            out = out.drop_duplicates(subset=["date", "time"], keep="last")
            out = out.sort_values(["date", "time"]).reset_index(drop=True)
            out.to_parquet(fp, index=False)
            updated.add(code)
            if i % 10 == 0:
                log.append(f"    ... {i}/{len(codes)}")
    finally:
        # 收尾的 logout 同样会卡在坏连接上 —— 卡在这里，后面的封板特征、
        # 最后那份报告全都不执行，人看到的只是「卡住了，没有任何输出」。
        run_with_timeout(bs.logout, BS_SESSION_TIMEOUT)

    log.append(f"  更新 {len(updated)} 只 | 失败 {len(failed)} 只"
               + (f" | 无需请求 {skipped} 只（它们的上榜日都已覆盖，"
                  f"只是 target 那天没上榜）" if skipped else ""))
    if failed:
        log.append(f"  失败清单（前 10）：{failed[:10]}")
    return updated


# ---------------------------------------------------------------- D 封板特征
def step_seal(codes: set[str], lhb_dates: list[str], log: list) -> None:
    """只重算这几只票在新增上榜日的封板特征，追加到现有文件。"""
    from src.features.seal import build_seal_features

    if not codes or not lhb_dates:
        log.append("\n[D] 封板特征：无新增，跳过")
        return
    if not SEAL.exists():
        log.append("\n[D] [!] seal_features.parquet 不存在，请先跑 10_build_seal_features.py")
        return

    seal = pd.read_parquet(SEAL)
    seal["date"] = pd.to_datetime(seal["date"]).dt.strftime("%Y-%m-%d")
    # 想要的是「真实存在过的 (代码, 上榜日)」里缺的那些，不是 codes × dates 的笛卡尔积。
    # 用全组合会造出一堆从来没上榜的配对：它们永远算不出封板特征，于是每一轮都被
    # 当成「待算」，把这几只票反复重算一遍（27 只 × 30 天 ≈ 800 个假缺口）。
    want = (pd.read_parquet(LHB_MB)[["代码", "上榜日"]]
            .rename(columns={"代码": "code", "上榜日": "date"}))
    want["code"] = want["code"].astype(str).str.zfill(6)
    want["date"] = pd.to_datetime(want["date"]).dt.strftime("%Y-%m-%d")
    want = want.drop_duplicates()
    want = want[want["code"].isin(set(codes))
                & want["date"].isin(set(lhb_dates))].reset_index(drop=True)
    if not len(want):
        log.append("\n[D] 封板特征：目标里没有真实上榜的配对，跳过")
        return
    todo = want.merge(seal[["code", "date", "s_is_zt"]], on=["code", "date"], how="left")
    need = todo[todo["s_is_zt"].isna()]
    missing = need["code"].unique().tolist()
    log.append(f"\n[D] 封板特征：目标 {len(want)} 对，已有 "
               f"{len(want) - len(need)} 对，待算 {len(need)} 对 / {len(missing)} 只")

    if not missing:
        return

    parts, failed = [], []
    for code in missing:
        mfp = MINUTE / f"{bs_code(code)}.parquet"
        dfp = DAILY / f"{code}.parquet"
        if not mfp.exists() or not dfp.exists():
            failed.append(code)
            continue
        try:
            minute = pd.read_parquet(mfp)
            daily = pd.read_parquet(dfp)
            feat = build_seal_features(minute, daily, code)
            if not feat.empty:
                feat["date"] = pd.to_datetime(feat["date"]).dt.strftime("%Y-%m-%d")
                feat = feat[feat["date"].isin(lhb_dates)]
                if not feat.empty:
                    parts.append(feat)
        except Exception:
            failed.append(code)

    if not parts:
        log.append(f"  没有新封板特征（失败 {len(failed)} 只）")
        return

    new = pd.concat(parts, ignore_index=True)
    for c in seal.columns:
        if c not in new.columns:
            new[c] = pd.NA
    new = new[[c for c in seal.columns]]
    out = pd.concat([seal, new], ignore_index=True)
    out = out.drop_duplicates(subset=["code", "date"], keep="last")
    out = out.sort_values(["date", "code"]).reset_index(drop=True)
    out.to_parquet(SEAL, index=False)
    log.append(f"  追加 {len(new)} 行（{len(parts)} 只），"
               f"seal_features {len(seal):,} → {len(out):,} 行")
    if failed:
        log.append(f"  失败 {len(failed)} 只：{failed[:10]}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=6, help="回溯自然日数（默认 6）")
    ap.add_argument("--backfill-days", type=int, default=2,
                    help="至少回填最近 N 个交易日（默认 2）；检测到漏跑会自动扩大到全部缺口")
    ap.add_argument("--skip-minute", action="store_true", help="跳过分钟线（快速试跑）")
    ap.add_argument("--skip-daily", action="store_true", help="跳过日线")
    args = ap.parse_args()

    log = [f"=== Step 21: 增量补数  {datetime.now():%Y-%m-%d %H:%M} ==="]

    codes, dates, bt_codes = step_lhb(args.days, args.backfill_days, log)
    if not args.skip_daily:
        # 日线要带上买点股票（它们的 T+1/T+2 开盘价是算收益的唯一来源）
        step_daily(codes | bt_codes, dates, log)
    if not args.skip_minute:
        # 分钟线只要当轮在榜的票。买点股票不进来 —— 白拉几十只，还最容易挂起。
        step_minute(codes, dates, log)
        # 封板特征按「本次涉及的股票」算，不能只传 step_minute 的返回值：
        # 分钟线早就是最新的时候 got 是空集，但那几天的封板特征照样缺。
        # 2026-12-01 实测：12-01 上榜 60 只，封板特征一条没生成，体检报
        # 「最新上榜日有 0 条」。step_seal 内部按 (code, date) 去重，传全量不会重算。
        step_seal(codes, dates, log)

    # 收尾体检
    log.append("\n=== 体检 ===")
    lhb = pd.read_parquet(LHB_MB)
    lhb["上榜日"] = pd.to_datetime(lhb["上榜日"])
    latest_day = lhb["上榜日"].max()
    # 不能拿固定的 000001 当代表 —— 它不在最新上榜名单里，日线本来就该停在更早的日期
    probe = lhb[lhb["上榜日"] == latest_day]["代码"].unique()
    ok = 0
    for c in probe:
        fp = DAILY / f"{c}.parquet"
        if not fp.exists():
            continue
        d = pd.read_parquet(fp)
        if str(pd.to_datetime(d["date"]).max().date()) >= str(latest_day.date()):
            ok += 1
    log.append(f"  龙虎榜最新    {latest_day.date()} （{len(lhb):,} 条）")
    log.append(f"  该日上榜 {len(probe)} 只，日线已同步 {ok} 只"
               + ("  [OK]" if ok == len(probe) else "  [!!] 有缺口，标签会算错"))
    if SEAL.exists():
        s = pd.read_parquet(SEAL)
        n_new = int((pd.to_datetime(s["date"]) >= latest_day).sum()) if len(s) else 0
        log.append(f"  封板特征最新  {pd.to_datetime(s['date']).max().date()} "
                   f"（{len(s):,} 行，最新上榜日有 {n_new} 条）")

    text = "\n".join(log)
    print(text)
    (PROC / "update_latest_report.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
