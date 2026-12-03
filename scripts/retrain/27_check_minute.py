"""回补质量抽查：每天 K 线根数、新增日期可复现性、有无破坏原有行。

用法：
    ./.venv/Scripts/python.exe scripts/retrain/27_check_minute.py --n 5
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MINUTE = ROOT / "data" / "raw" / "minute"
DONE = ROOT / "_tmp" / "minute_backfill_done.txt"
DATA = ROOT / "data" / "processed" / "dataset_v1.parquet"


def bs_code(code: str) -> str:
    return ("sh." if str(code).startswith("6") else "sz.") + code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="抽查几只票做 baostock 复核")
    args = ap.parse_args()

    done = [ln.split("\t")[0].strip() for ln in DONE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"已完成 {len(done)} 只\n")

    # ---- 1. 结构检查：每天根数、code 列、日期范围 ----
    print("=== 1. 文件结构（每票）===")
    bad = []
    rows = []
    for code in done:
        fp = MINUTE / f"{bs_code(code)}.parquet"
        if not fp.exists():
            bad.append((code, "文件不存在"))
            continue
        d = pd.read_parquet(fp)
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        per_day = d.groupby("date").size()
        n48 = int((per_day == 48).sum())
        odd = per_day[per_day != 48]
        rows.append({
            "代码": code, "总行数": len(d), "交易日": d["date"].nunique(),
            "48根占比": round(n48 / len(per_day) * 100, 1),
            "异常日数": len(odd),
            "code列缺失": int(d["code"].isna().sum()) if "code" in d.columns else -1,
            "最早": d["date"].min(), "最晚": d["date"].max(),
        })
        if n48 / len(per_day) < 0.9:
            bad.append((code, f"48根占比仅 {n48/len(per_day)*100:.0f}%"))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))

    print(f"\n48 根占比 < 90% 的票：{len([b for b in bad if '48根' in b[1]])} 只")
    for b in bad:
        print("  ", b)

    # ---- 2. 覆盖检查：dataset 里这些票的缺失日，现在文件里有了吗 ----
    print("\n=== 2. 缺失日是否补上 ===")
    df = pd.read_parquet(DATA, columns=["代码", "上榜日", "s_n_bars"])
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    miss = df[df["s_n_bars"].isna()]
    tot = filled = 0
    detail = []
    for code in done:
        fp = MINUTE / f"{bs_code(code)}.parquet"
        if not fp.exists():
            continue
        have = set(pd.to_datetime(pd.read_parquet(fp, columns=["date"])["date"])
                   .dt.strftime("%Y-%m-%d"))
        ds = miss[miss["代码"].astype(str) == code]["上榜日"].dt.strftime("%Y-%m-%d").tolist()
        got = [x for x in ds if x in have]
        tot += len(ds)
        filled += len(got)
        detail.append({"代码": code, "缺失日": len(ds), "已补上": len(got),
                       "未补上": len(ds) - len(got)})
    print(pd.DataFrame(detail).to_string(index=False))
    print(f"\n合计：{filled}/{tot} = {filled/max(tot,1)*100:.1f}% 的缺失日已有数据")

    # ---- 3. baostock 复核：抽 n 只，重新拉一个新增日期比对 ----
    print(f"\n=== 3. baostock 复核（随机 {args.n} 只各抽 1 个新增日期）===")
    import baostock as bs

    cand = [r for r in detail if r["已补上"] > 0]
    pick = pd.Series([r["代码"] for r in cand]).sample(
        min(args.n, len(cand)), random_state=7).tolist() if cand else []

    lg = bs.login()
    if lg.error_code != "0":
        print("  登录失败，跳过复核")
        return

    try:
        for code in pick:
            fp = MINUTE / f"{bs_code(code)}.parquet"
            d = pd.read_parquet(fp)
            d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
            ds = miss[miss["代码"].astype(str) == code]["上榜日"].dt.strftime("%Y-%m-%d").tolist()
            day = [x for x in ds if x in set(d["date"])][0]
            got = d[d["date"] == day].sort_values("time").reset_index(drop=True)

            rs = bs.query_history_k_data_plus(
                bs_code(code), "date,time,open,high,low,close,volume,amount",
                day, day, "5", "3")
            rows_ = []
            while rs.error_code == "0" and rs.next():
                rows_.append(rs.get_row_data())
            ref = pd.DataFrame(rows_, columns=rs.fields)
            for c in ("open", "high", "low", "close", "volume", "amount"):
                ref[c] = pd.to_numeric(ref[c], errors="coerce")

            same_n = len(got) == len(ref)
            diff = 0.0
            if same_n and len(ref):
                diff = float((got["close"].to_numpy() - ref["close"].to_numpy()).__abs__().max())
            print(f"  {code} {day}: 本地 {len(got)} 根 / 服务器 {len(ref)} 根 | "
                  f"根数一致 {same_n} | 收盘价最大差 {diff:.4f}")
    finally:
        bs.logout()


if __name__ == "__main__":
    main()
