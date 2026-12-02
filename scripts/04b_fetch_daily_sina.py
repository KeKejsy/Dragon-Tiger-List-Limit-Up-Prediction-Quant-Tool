"""Step 4b: 用新浪补日线（东财 push2 限流时的备用通道）。

为什么可以混用两个源
  实测同一只股票、1541-1672 个重叠交易日，新浪与东财的**收盘价最大差 0.0000**。
  唯一差别是 `preclose`：
    东财 = 交易所口径（除权日正确）
    新浪 = 前一日收盘（除权日会偏，除权幅度小的日子偏差也小）
  所以混用不会造成价格口径不一致，只会在除权日让标签略偏。
  等东财解封后，可用 scripts/04_fetch_daily.py 重取覆盖，把 preclose 升级成精确值。

输出
  data/raw/daily/{code}.parquet    与 04 脚本同 schema，多一列 src 与 float_cap
  data/raw/daily_sina_manifest.csv

新浪字段：date open high low close volume amount outstanding_share turnover
  volume 单位是**股**（东财是手，差 100 倍）。
  ⚠️ 这里原先写的是「量能特征只用比值，不受影响」——**这是错的**。
  比值要求分子分母同单位：混源文件里「当日(股) / 前5日均量(手)」会虚高 100 倍，
  p_vol_ratio 直接变成 120 左右。2026-11-28 已把全库新浪行统一换算成手，
  并在 21_update_latest.py 里做同样处理。新增数据不要再犯。
  outstanding_share 是流通股本，乘收盘价即流通市值。
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "data" / "meta"
OUT = ROOT / "data" / "raw" / "daily"
OUT.mkdir(parents=True, exist_ok=True)
MANIFEST = ROOT / "data" / "raw" / "daily_sina_manifest.csv"

SLEEP = 0.45
START = "2015-01-01"     # 比 2020 再往前留一段，给动量特征和上市天数用
END = "2026-11-26"       # 与龙虎榜数据截止日对齐


def sina_code(code: str) -> str:
    return ("sh" if code.startswith("6") else "sz") + code


def normalize(raw: pd.DataFrame, code: str) -> pd.DataFrame | None:
    """把新浪原始表整成与 04（东财）同 schema 的日线。抽出来是为了能单测单位换算。"""
    if raw is None or len(raw) <= 30:
        return None
    d = raw.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume", "amount"):
        d[c] = pd.to_numeric(d[c], errors="coerce")

    # 新浪 volume 单位是「股」，东财是「手」，差 100 倍。必须换算成手。
    # 只做比值也不行：混源文件里「当日(股)/前5日均量(手)」会虚高 100 倍，
    # 量比直接变成 120，模型会误判成「放量 80 倍 = 必涨停」。
    # 与 21_update_latest.py 的增量路径保持同一写法，否则两条路建出来的库不一致。
    d["volume"] = (d["volume"] / 100).round()

    d["preclose"] = d["close"].shift(1)
    d = d[(d["date"] >= pd.Timestamp(START)) & (d["date"] <= pd.Timestamp(END))].copy()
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

    cols = ["code", "date", "open", "high", "low", "close", "preclose",
            "volume", "amount", "amplitude", "pct_chg", "chg", "turn", "float_cap", "src"]
    return d[[c for c in cols if c in d.columns]]


def fetch_one(code: str) -> tuple[pd.DataFrame | None, str]:
    import akshare as ak

    try:
        raw = ak.stock_zh_a_hist_sina(symbol=sina_code(code))
        if raw is None or len(raw) <= 30:
            return None, "empty"
        out = normalize(raw, code)
        return (out, "ok") if out is not None else (None, "empty")
    except Exception as e:
        name = type(e).__name__
        return None, f"error:{name}"


def main():
    uni = pd.read_csv(META / "universe_main_board.csv", dtype={"代码": str})
    codes = uni["代码"].str.zfill(6).tolist()
    # 已用东财落盘的保留，只补缺的
    done = {p.stem for p in OUT.glob("*.parquet")}
    todo = [c for c in codes if c not in done]

    print(f"=== Step 4b: 新浪补日线 ===", flush=True)
    print(f"股票池 {len(codes)} | 已有 {len(done)} | 待补 {len(todo)}", flush=True)
    if not todo:
        print("没有缺口")
        return

    recs, t0, ok, fail = [], time.time(), 0, 0
    for i, code in enumerate(todo, 1):
        df, status = fetch_one(code)
        if df is not None:
            df.to_parquet(OUT / f"{code}.parquet", index=False)
            ok += 1
        else:
            fail += 1
        recs.append(dict(code=code, rows=0 if df is None else len(df), status=status,
                         fetched_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

        if i % 50 == 0:
            el = time.time() - t0
            print(f"  [{i}/{len(todo)}] ok={ok} fail={fail} | {el/i:.2f}s/只 "
                  f"| 剩余约 {el/i*(len(todo)-i)/60:.0f} 分钟", flush=True)
        time.sleep(SLEEP)

    pd.DataFrame(recs).to_csv(MANIFEST, index=False, encoding="utf-8")
    print(f"\n完成 ok={ok} fail={fail} | {(time.time()-t0)/60:.1f} 分钟")
    if fail:
        print(pd.DataFrame(recs).query("status != 'ok'").head(10).to_string(index=False))


if __name__ == "__main__":
    main()
