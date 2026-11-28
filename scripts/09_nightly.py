"""Step 9: 夜间数据补全调度器（日线 + 5 分钟线），可被反复调用。

设计目标
  1. **幂等**：随时杀掉、随时重跑，已完成的自动跳过。
  2. **有预算**：单次运行最多 N 分钟就收工，方便被定时任务反复拉起。
  3. **有熔断**：连续失败就整体降温，不在限流状态里空转烧时间。

两个阶段
  A 日线：补 data/raw/daily 的缺口。首选新浪（稳、0.78s/只、31 年历史），
          失败再试东财（preclose 是交易所口径，更准，但 push2 会限流）。
  B 5 分钟线：baostock，按上榜次数从多到少排优先级，把每只票的上榜日
          扩展成 ±7 天并合并区间，一只票通常 1-4 次请求。

用法
  ./.venv/Scripts/python.exe scripts/09_nightly.py                 # 默认 55 分钟
  ./.venv/Scripts/python.exe scripts/09_nightly.py --minutes 20 --only daily
  ./.venv/Scripts/python.exe scripts/09_nightly.py --only minute
"""
import argparse
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

warnings = __import__("warnings")
warnings.filterwarnings("ignore")   # 新浪对退市股的股本警告会大量刷屏，压掉

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DAILY = ROOT / "data" / "raw" / "daily"
MINUTE = ROOT / "data" / "raw" / "minute"
META = ROOT / "data" / "meta"
LOG = ROOT / "data" / "nightly.log"

PAD = 1     # 上榜日前后各 1 天。封板行为只看当天，±1 天顺带把连续上榜合并成一段，
            # 行数从 ±7 天的 1,200 万降到约 330 万，夜间能跑完
SINA_START, SINA_END = "2015-01-01", "2026-11-26"
MINUTE_FIELDS = "date,time,open,high,low,close,volume,amount"


def log(msg: str):
    line = f"[{datetime.now().strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


LOCK = ROOT / "data" / ".nightly.lock"


def _pid_alive(pid: int) -> bool:
    """Windows 下判断进程是否存活。不能用 os.kill(pid,0)——那会真的杀进程。"""
    import subprocess
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                             capture_output=True, text=True, timeout=15).stdout
        return str(pid) in out
    except Exception:
        return False


def acquire_lock() -> bool:
    """已有实例在跑就退出，避免定时任务和后台任务重复拉取同一批数据。"""
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text().split(",")[0])
        except Exception:
            pid = -1
        age_min = (time.time() - LOCK.stat().st_mtime) / 60
        if pid > 0 and _pid_alive(pid) and age_min < 90:
            return False
        log(f"发现陈旧锁（pid={pid}, {age_min:.0f} 分钟前），接管")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(f"{os.getpid()},{datetime.now().isoformat()}")
    return True


def release_lock():
    try:
        LOCK.unlink()
    except Exception:
        pass


# ---------------- 阶段 A：日线 ----------------

def fetch_sina(code: str):
    import akshare as ak

    sym = ("sh" if code.startswith("6") else "sz") + code
    raw = ak.stock_zh_a_hist_sina(symbol=sym)
    if raw is None or len(raw) <= 30:
        return None
    d = raw.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume", "amount"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["preclose"] = d["close"].shift(1)
    d = d[(d["date"] >= pd.Timestamp(SINA_START)) & (d["date"] <= pd.Timestamp(SINA_END))]
    d = d[d["preclose"].notna()]
    if len(d) < 60:
        return None
    d["pct_chg"] = (d["close"] / d["preclose"] - 1) * 100
    d["chg"] = d["close"] - d["preclose"]
    d["amplitude"] = (d["high"] - d["low"]) / d["preclose"] * 100
    d["turn"] = pd.to_numeric(d.get("turnover"), errors="coerce") * 100
    d["float_cap"] = d["close"] * pd.to_numeric(d.get("outstanding_share"), errors="coerce")
    d["code"] = code
    d["src"] = "sina"
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    cols = ["code", "date", "open", "high", "low", "close", "preclose", "volume",
            "amount", "amplitude", "pct_chg", "chg", "turn", "float_cap", "src"]
    return d[[c for c in cols if c in d.columns]]


def fetch_em(code: str):
    import akshare as ak

    raw = ak.stock_zh_a_hist_em(symbol=code, period="daily", start_date="20200101",
                                end_date="20261126", adjust="")
    if raw is None or len(raw) == 0:
        return None
    d = raw.rename(columns={"日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
                            "最低": "low", "成交量": "volume", "成交额": "amount",
                            "振幅": "amplitude", "涨跌幅": "pct_chg", "涨跌额": "chg",
                            "换手率": "turn"})
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    d["code"] = code
    d["preclose"] = (d["close"] - d["chg"]).round(4)
    d["src"] = "em"
    cols = ["code", "date", "open", "high", "low", "close", "preclose", "volume",
            "amount", "amplitude", "pct_chg", "chg", "turn", "src"]
    return d[[c for c in cols if c in d.columns]]


def phase_daily(deadline: float) -> bool:
    """补日线缺口。返回是否全部完成。"""
    uni = pd.read_csv(META / "universe_main_board.csv", dtype={"代码": str})
    codes = uni["代码"].str.zfill(6).tolist()
    done = {p.stem for p in DAILY.glob("*.parquet")}
    todo = [c for c in codes if c not in done]
    log(f"日线：总 {len(codes)} | 已有 {len(done)} | 待补 {len(todo)}")
    if not todo:
        return True

    ok = fail = 0
    for i, code in enumerate(todo, 1):
        if time.time() > deadline:
            log(f"日线：时间用尽，本轮补了 {ok} 只，剩 {len(todo) - i + 1} 只")
            return False
        df = None
        try:
            df = fetch_sina(code)
        except Exception as e:
            log(f"  新浪 {code} 失败 {type(e).__name__}，试东财")
        if df is None:
            try:
                df = fetch_em(code)
                time.sleep(0.6)
            except Exception as e:
                if "RateLimit" in type(e).__name__:
                    log("  东财限流，本轮跳过这只")
                df = None
        if df is not None:
            df.to_parquet(DAILY / f"{code}.parquet", index=False)
            ok += 1
        else:
            fail += 1
        if i % 100 == 0:
            log(f"  日线 [{i}/{len(todo)}] ok={ok} fail={fail}")
        time.sleep(0.25)

    log(f"日线：本轮 ok={ok} fail={fail}")
    # 允许极少数失败（已退市股在新浪/东财都拿不到），覆盖率 99.5% 就算齐
    total = len(codes)
    have = len({p.stem for p in DAILY.glob("*.parquet")})
    log(f"日线覆盖 {have}/{total} = {have/total*100:.2f}%")
    return have / total >= 0.995


# ---------------- 阶段 B：5 分钟线 ----------------

def merge_windows(dates, pad=PAD):
    spans = []
    for d in sorted(dates):
        dt = datetime.strptime(d[:10], "%Y-%m-%d")
        spans.append((dt - timedelta(days=pad), dt + timedelta(days=pad)))
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1] + timedelta(days=1):
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return [(s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")) for s, e in merged]


def minute_plan() -> list[tuple[str, list, int]]:
    from src.features.lhb import POOL_OTHER, classify_pool

    lhb = pd.read_parquet(ROOT / "data" / "raw" / "lhb" / "lhb_main_board.parquet")
    lhb = lhb[lhb["上榜原因"].map(classify_pool) != POOL_OTHER].copy()
    lhb["上榜日"] = lhb["上榜日"].astype(str)
    lhb["bs_code"] = lhb["代码"].map(lambda c: ("sh." if c.startswith("6") else "sz.") + c)

    plans = []
    for code, g in lhb.groupby("bs_code"):
        if (MINUTE / f"{code}.parquet").exists():
            continue
        plans.append((code, merge_windows(g["上榜日"].unique().tolist()), len(g)))
    # 上榜次数多的先做，这样部分完成也能覆盖大部分样本
    plans.sort(key=lambda x: -x[2])
    return plans


def phase_minute(deadline: float):
    import baostock as bs

    socket.setdefaulttimeout(25)
    plans = minute_plan()
    done = len(list(MINUTE.glob("*.parquet")))
    log(f"5分钟线：已完成 {done} | 本轮待拉 {len(plans)} | "
        f"总区间数 {sum(len(w) for _, w, _ in plans)}")
    if not plans:
        return True

    def login():
        for i in range(3):
            lg = bs.login()
            if lg.error_code == "0":
                return True
            time.sleep(10 * (i + 1))
        return False

    if not login():
        log("baostock login 失败，本轮放弃分钟线")
        return False

    ok = fail = 0
    consec_fail = 0
    cooldowns = 0
    try:
        for i, (code, windows, n_lhb) in enumerate(plans, 1):
            if time.time() > deadline:
                log(f"5分钟线：时间用尽，本轮 ok={ok}，剩 {len(plans) - i + 1} 只")
                return False

            frames, bad = [], False
            for s, e in windows:
                got = None
                for attempt in range(2):
                    try:
                        rs = bs.query_history_k_data_plus(code, MINUTE_FIELDS, s, e, "5", "3")
                        rows = []
                        while rs.error_code == "0" and rs.next():
                            rows.append(rs.get_row_data())
                        if rs.error_code != "0":
                            raise RuntimeError(rs.error_code)
                        got = pd.DataFrame(rows, columns=rs.fields)
                        break
                    except Exception:
                        if attempt == 1:
                            bad = True
                        else:
                            time.sleep(3)
                            login()
                if got is not None and not got.empty:
                    frames.append(got)
                time.sleep(0.25)

            if bad or not frames:
                fail += 1
                consec_fail += 1
                if consec_fail >= 5:
                    cooldowns += 1
                    if cooldowns >= 3:
                        log("5分钟线：连续 3 轮降温仍失败，判定 baostock 配额耗尽，本轮退出")
                        return False
                    log(f"5分钟线：连续失败 {consec_fail} 只，整体降温 15 分钟（第 {cooldowns} 次）")
                    time.sleep(900)
                    login()
                    consec_fail = 0
            else:
                consec_fail = 0
                df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "time"])
                for col in ("open", "high", "low", "close", "volume", "amount"):
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                df["code"] = code
                df.sort_values(["date", "time"]).to_parquet(MINUTE / f"{code}.parquet", index=False)
                ok += 1

            if i % 20 == 0:
                left = (deadline - time.time()) / 60
                log(f"  分钟线 [{i}/{len(plans)}] ok={ok} fail={fail} | 剩余预算 {left:.0f} 分钟")
    finally:
        try:
            bs.logout()
        except Exception:
            pass

    log(f"5分钟线：本轮 ok={ok} fail={fail}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=55)
    ap.add_argument("--only", choices=["daily", "minute", "both"], default="both")
    args = ap.parse_args()

    if not acquire_lock():
        log("已有实例在跑，本次退出")
        return

    try:
        deadline = time.time() + args.minutes * 60
        log(f"==== 夜间补数开始，预算 {args.minutes} 分钟，阶段={args.only} ====")

        daily_done = minute_done = None
        if args.only in ("daily", "both"):
            daily_done = phase_daily(deadline)

        # 日线齐了就顺手把数据集重建出来，早上起来能直接看
        if daily_done and (proc := ROOT / "scripts" / "05_build_dataset.py").exists():
            log("日线已齐，重建数据集…")
            r = subprocess.run([sys.executable, str(proc)], cwd=str(ROOT),
                               capture_output=True, text=True)
            log(f"数据集重建{'成功' if r.returncode == 0 else '失败: ' + r.stderr[-300:]}")

        if args.only in ("minute", "both") and time.time() < deadline:
            minute_done = phase_minute(deadline)

        log(f"==== 结束：日线{'全部完成' if daily_done else ('未跑' if daily_done is None else '仍有缺口')}"
            f" | 分钟线{'全部完成' if minute_done else ('未跑' if minute_done is None else '仍有缺口')} ====")
    finally:
        release_lock()


if __name__ == "__main__":
    main()
