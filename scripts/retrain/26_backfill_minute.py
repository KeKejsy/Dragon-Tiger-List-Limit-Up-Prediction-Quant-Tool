"""Step 26（重训专用）: 回补历史分钟线 —— 让训练集和推理时的 s_* 特征同口径。

为什么需要这个脚本
    2026-12-02 查出来的结构性问题：dataset_v1 里非核心池票 83.4% 没有分钟线，
    有分钟线的那 16.6% 次日涨停率 27.2%，没有的只有 5.1%。而「有没有分钟线」
    几乎等价于「这票是不是曾经进过涨幅榜」（5,309 只里 5,307 只曾进核心池，
    因为 02 历史上只给涨得好的票拉过）。

    模型于是把 s_n_bars 当成了「前龙头」的代理，而不是「今天有没有封过板」。
    推理时 daily.bat 每天给全部上榜票拉分钟线，覆盖率 100%，模型就把每一只
    都当成前龙头 —— 11-26 起非核心池预测中位 56%，实际涨停率 12.8%。

    补齐全历史，让训练集也接近 100% 覆盖，这个代理关系才会消失。

抗中断设计（全量 14~20 小时，中途一定会遇到网络问题）
    1. 断点续跑   每完成一只追加一行 code<TAB>rows 到 _tmp/minute_backfill_done.txt
    2. 实时日志   每行都 flush 落盘，进程被杀也能看到停在哪只
    3. 单票超时   一只票总耗时超过 --max-minutes 就记失败跳过，不死磕
    4. 多轮重试   --rounds N 跑完一轮后对失败清单再跑，轮间 sleep 90s 等网络恢复
    5. 失败清单   _tmp/minute_backfill_fail.txt，--retry-failed 只跑这些
    6. 不轻易退出 连续失败只休息重连，不 break；网络恢复后同一进程继续
    7. 退出码     0 = 全部补完；2 = 还有剩余（run_backfill.bat 据此决定是否重启）

用法
    ./.venv/Scripts/python.exe scripts/retrain/26_backfill_minute.py --dry-run
    ./.venv/Scripts/python.exe scripts/retrain/26_backfill_minute.py --limit 50
    ./.venv/Scripts/python.exe scripts/retrain/26_backfill_minute.py --rounds 3
    ./.venv/Scripts/python.exe scripts/retrain/26_backfill_minute.py --retry-failed
    ./.venv/Scripts/python.exe scripts/retrain/26_backfill_minute.py --code 002272

安全
    - 只往已有文件里追加「文件里还没有的日期」，已有行一个字节不动
    - 已有行的 OHLCV 由 27_check_minute.py 复核

跑完之后必须做
    10_build_seal_features.py -> 03_build_features.py -> 05_build_dataset.py
"""
import argparse
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "processed" / "dataset_v1.parquet"
MINUTE = ROOT / "data" / "raw" / "minute"
TMP = ROOT / "_tmp"
DONE = TMP / "minute_backfill_done.txt"
FAIL = TMP / "minute_backfill_fail.txt"
LOG = TMP / "minute_backfill_log.txt"

MINUTE_FIELDS = "date,time,open,high,low,close,volume,amount"
COLS = ["date", "time", "open", "high", "low", "close", "volume", "amount", "code"]
PAD_DAYS = 7
MINUTE_TIMEOUT = 30       # 单次 query 硬超时基数
MINUTE_RETRY = 3          # 单票内重试次数（外层还有 --rounds）
MAX_WINDOWS = 20
BS_SESSION_TIMEOUT = 10
SLEEP_BETWEEN = 0.25
DEAD_STREAK_LIMIT = 5     # 连续几只失败后休息重连，不退出


def bs_code(code: str) -> str:
    return ("sh." if str(code).startswith("6") else "sz.") + code


def log(msg: str) -> None:
    """实时落盘。原版只在结束时 write_text，进程被杀就什么也没留下。"""
    print(msg, flush=True)
    TMP.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def run_with_timeout(fn, timeout: float):
    """在 daemon 线程里跑 fn，超时返回 (None, 'timeout')。baostock 会偶发挂起。"""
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


def merge_windows(days: list[str], pad: int = PAD_DAYS) -> list[tuple[str, str]]:
    """把缺失的上榜日拆成请求区间，**只合并真正重叠的**。

    反例（21 里踩过）：留 1 天余量会把「每 14 天上一次榜」的票串成一整年窗口，
    一次性拉 5 万根 5 分钟线，baostock 直接 Error -5。

    这里用 s <= prev_e 判定重叠（闭区间相接才算），中间有缝就单开一段。
    """
    if not days:
        return []
    spans = []
    for d in sorted(days):
        dt = pd.Timestamp(d)
        spans.append(((dt - timedelta(days=pad)).strftime("%Y-%m-%d"),
                      (dt + timedelta(days=pad)).strftime("%Y-%m-%d")))
    merged = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def load_done() -> set[str]:
    if not DONE.exists():
        return set()
    out = set()
    for ln in DONE.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            out.add(ln.split("\t")[0])
    return out


def mark_done(code: str, rows: int) -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    with DONE.open("a", encoding="utf-8") as f:
        f.write(f"{code}\t{rows}\n")


def load_fail() -> list[str]:
    if not FAIL.exists():
        return []
    return [ln.strip() for ln in FAIL.read_text(encoding="utf-8").splitlines() if ln.strip()]


def save_fail(codes: list[str]) -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    FAIL.write_text("\n".join(codes) + ("\n" if codes else ""), encoding="utf-8")


def fetch_one(bs, code: str, missing_days: list[str],
              max_seconds: float) -> tuple[int, str | None, bool]:
    """补一只票，返回 (新增行数, 错误, 是否空结果)。已有行不动。"""
    t_start = time.time()
    fp = MINUTE / f"{bs_code(code)}.parquet"

    cur = pd.DataFrame()
    have: set[str] = set()
    if fp.exists():
        cur = pd.read_parquet(fp)
        cur["date"] = pd.to_datetime(cur["date"]).dt.strftime("%Y-%m-%d")
        have = set(cur["date"].unique())

    todo_days = [d for d in missing_days if d not in have]
    if not todo_days:
        return 0, None, False

    windows = merge_windows(todo_days)
    dropped = 0
    if len(windows) > MAX_WINDOWS:
        dropped = len(windows) - MAX_WINDOWS
        windows = windows[:MAX_WINDOWS]
    if dropped:
        log(f"    {code} 共 {len(windows) + dropped} 段，本轮只补前 {len(windows)} 段")

    bcode = bs_code(code)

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
            time.sleep(SLEEP_BETWEEN)
        return out

    frames, err = None, None
    for attempt in range(MINUTE_RETRY):
        if time.time() - t_start > max_seconds:
            return 0, f"单票超时 {max_seconds:.0f}s（{len(windows)} 段）", False
        timeout = min(240.0, MINUTE_TIMEOUT * max(1, len(windows)))
        frames, err = run_with_timeout(_pull, timeout)
        if err is None:
            break
        # 挂住的查询攥着连接，必须断开重建；logout/login 本身也可能卡死
        run_with_timeout(bs.logout, BS_SESSION_TIMEOUT)
        run_with_timeout(bs.login, BS_SESSION_TIMEOUT)
        time.sleep(1.5 * (attempt + 1))

    if err is not None:
        return 0, err, False
    if not frames:
        return 0, None, True

    add = pd.concat(frames, ignore_index=True)
    for c in ("open", "high", "low", "close", "volume", "amount"):
        add[c] = pd.to_numeric(add[c], errors="coerce")
    add["date"] = pd.to_datetime(add["date"]).dt.strftime("%Y-%m-%d")
    # 21 的 step_minute 追加时没回填 code，导致 200 个文件、93 万行 code 为 NaN。
    # 本脚本写新行时补上，保持与原文件同列同序。
    add["code"] = bcode
    add = add[COLS]

    # 关键：只保留文件里还没有的日期。±7 天的窗口会覆盖到已经拉过的日子，
    # 用 concat+keep='last' 会把这些行替换成新拉的 —— 哪怕数值一致，也是动了历史。
    add = add[~add["date"].isin(have)]
    if not len(add):
        return 0, None, False

    out = pd.concat([cur, add], ignore_index=True) if len(cur) else add
    out = out.drop_duplicates(subset=["date", "time"], keep="first")
    out = out.sort_values(["date", "time"]).reset_index(drop=True)
    out.to_parquet(fp, index=False)
    return len(add), None, False


def build_plan(limit: int | None, only: str | None):
    df = pd.read_parquet(DATA, columns=["代码", "上榜日", "s_n_bars"])
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    miss = df[df["s_n_bars"].isna()].copy()
    if only:
        miss = miss[miss["代码"].astype(str) == only]
    g = (miss.groupby("代码")["上榜日"]
         .agg(days="size", first="min", last="max")
         .sort_values("days", ascending=False))
    if limit:
        g = g.head(limit)
    by_code = {str(k): sorted(v.dt.strftime("%Y-%m-%d").unique())
               for k, v in miss.groupby("代码")["上榜日"]}
    return g, by_code


def run_round(bs, todo: list[str], by_code: dict, args, rnd: int):
    ok = empty = 0
    rows_added = 0
    failed: list[str] = []
    dead_streak = 0
    t0 = time.time()

    for i, code in enumerate(todo, 1):
        days = by_code.get(code, [])
        if not days:
            mark_done(code, 0)
            ok += 1
            continue

        n, e, is_empty = fetch_one(bs, code, days, args.max_minutes * 60)

        if e is not None:
            failed.append(code)
            dead_streak += 1
            log(f"  [r{rnd} {i}/{len(todo)}] {code} 失败：{e}")
            if dead_streak >= DEAD_STREAK_LIMIT:
                # 不退出。整批网络断掉时，等一会儿重连还能继续，退出就前功尽弃。
                log(f"  [!] 连续 {dead_streak} 只失败，休息 60 秒后重连继续")
                run_with_timeout(bs.logout, BS_SESSION_TIMEOUT)
                time.sleep(60)
                run_with_timeout(bs.login, BS_SESSION_TIMEOUT)
                dead_streak = 0
            continue

        dead_streak = 0
        if is_empty:
            empty += 1
            mark_done(code, 0)
            log(f"  [r{rnd} {i}/{len(todo)}] {code} 无数据（跳过）")
            continue

        ok += 1
        rows_added += n
        mark_done(code, n)
        if i % 10 == 0 or i <= 3:
            el = time.time() - t0
            eta = el / i * (len(todo) - i) / 60
            log(f"  [r{rnd} {i}/{len(todo)}] {code} +{n} 行 | 累计 {rows_added:,} | "
                f"{el/60:.1f} 分钟 | 剩余约 {eta:.0f} 分钟")

    return ok, empty, rows_added, failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="只处理缺口最多的前 N 只")
    ap.add_argument("--code", default=None, help="只补这一只")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不发请求")
    ap.add_argument("--rounds", type=int, default=1, help="失败后自动再来几轮")
    ap.add_argument("--retry-failed", action="store_true", help="只跑失败清单里的票")
    ap.add_argument("--max-minutes", type=float, default=6.0,
                    help="单票耗时上限（分钟），超过就跳过记失败，默认 6")
    ap.add_argument("--reset", action="store_true", help="清空进度与失败记录")
    args = ap.parse_args()

    if args.reset:
        for p in (DONE, FAIL, LOG):
            if p.exists():
                p.unlink()

    TMP.mkdir(parents=True, exist_ok=True)
    log("")
    log("=" * 70)
    log(f"=== 分钟线回补 {time.strftime('%Y-%m-%d %H:%M:%S')} ===")

    g, by_code = build_plan(args.limit, args.code)
    done = load_done()
    target = [c for c in g.index.astype(str)]
    todo = [c for c in target if c not in done]
    total_days = int(g.reindex(todo)["days"].fillna(0).sum()) if todo else 0

    if args.retry_failed:
        f = [c for c in load_fail() if c in by_code]
        todo = [c for c in f if c not in done]
        log(f"仅重试失败清单：{len(todo)} 只")

    log(f"目标 {len(target)} 只 | 已完成 {len(done)} | 本轮待补 {len(todo)} | 涉及票日 {total_days}")

    if args.dry_run:
        n_win = sum(len(merge_windows(by_code.get(c, []))) for c in todo)
        log(f"[dry-run] 约 {n_win} 段请求，未执行")
        for c in todo[:10]:
            r = g.loc[c]
            log(f"  {c}: {int(r['days'])} 个缺失日 -> "
                f"{len(merge_windows(by_code.get(c, [])))} 段，"
                f"{r['first'].date()} ~ {r['last'].date()}")
        return

    if not todo:
        log("没有要补的票。")
        return

    import baostock as bs

    lg, err = run_with_timeout(bs.login, BS_SESSION_TIMEOUT)
    if lg is None or lg.error_code != "0":
        why = err if lg is None else f"{lg.error_code} {lg.error_msg}"
        log(f"[!] baostock 登录失败：{why}")
        sys.exit(2)

    all_failed: list[str] = []
    grand_ok = grand_rows = 0
    t_all = time.time()

    try:
        for rnd in range(1, args.rounds + 1):
            todo = [c for c in todo if c not in load_done()]
            if not todo:
                break
            log(f"\n--- 第 {rnd}/{args.rounds} 轮：{len(todo)} 只 ---")
            ok, empty, rows, failed = run_round(bs, todo, by_code, args, rnd)
            grand_ok += ok
            grand_rows += rows
            all_failed = failed
            save_fail(failed)
            log(f"  第 {rnd} 轮：完成 {ok} | 无数据 {empty} | 失败 {len(failed)} | 新增 {rows:,} 行")
            if not failed:
                break
            if rnd < args.rounds:
                log(f"  {len(failed)} 只失败，休息 90 秒后重试")
                time.sleep(90)
    finally:
        run_with_timeout(bs.logout, BS_SESSION_TIMEOUT)

    remain = [c for c in target if c not in load_done()]
    log("")
    log(f"总计：完成 {grand_ok} 只 | 新增 {grand_rows:,} 行 | "
        f"耗时 {(time.time()-t_all)/60:.1f} 分钟 | 剩余未完成 {len(remain)} 只")
    if remain:
        log(f"剩余清单已存 {FAIL.name}，可用 --retry-failed 续跑")
        log("下一步：10_build_seal_features.py -> 03_build_features.py -> 05_build_dataset.py")
        sys.exit(2)
    log("全部完成。")
    log("下一步：10_build_seal_features.py -> 03_build_features.py -> 05_build_dataset.py")


if __name__ == "__main__":
    main()
