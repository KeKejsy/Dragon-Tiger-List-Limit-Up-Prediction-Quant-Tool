"""Step 1c: 从东财 datacenter-web (RPT_F10_BASIC_ORGINFO) 拉取全 A 股官方行业分类映射。

为什么选 RPT_F10_BASIC_ORGINFO
    1. 覆盖全部历史上市与已退市 A 股（无幸存者偏差，2020-2025 退市主板股同样有完整行业）。
    2. 提供东财三级官方行业 EM2016（如「金融-银行-股份制与城商行」），天然可拆出一级/二级/三级行业，
       以及证监会行业 INDUSTRYCSRC1、省份 PROVINCE。
    3. 显式不包含任何事后追授的概念标签（如 DeepSeek/低空经济），零静态概念前视风险；
       动态题材共振由 src/features/sector.py 基于过去 60 日历史收益率相关性严格因果计算。

输出：
    data/meta/stock_sector_map.parquet
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "data/meta"
META.mkdir(parents=True, exist_ok=True)
OUT_FP = META / "stock_sector_map.parquet"

URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
COLS = "SECURITY_CODE,SECURITY_NAME_ABBR,EM2016,INDUSTRYCSRC1,PROVINCE,SECURITY_TYPE_CODE"
PAGE_SIZE = 500


def _fetch_page(page: int) -> tuple[int, list[dict]]:
    params = {
        "reportName": "RPT_F10_BASIC_ORGINFO",
        "columns": COLS,
        "filter": '(SECURITY_TYPE_CODE="058001001")',
        "pageNumber": str(page),
        "pageSize": str(PAGE_SIZE),
        "sortTypes": "1",
        "sortColumns": "SECURITY_CODE",
        "source": "WEB",
        "client": "WEB",
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    last_err = None
    for attempt in range(5):
        try:
            r = requests.get(URL, params=params, headers=headers, timeout=20)
            r.raise_for_status()
            res = r.json().get("result") or {}
            return int(res.get("pages", 0)), res.get("data") or []
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Page {page} failed: {last_err}")


def fetch_all_a_industries() -> pd.DataFrame:
    pages, rows = _fetch_page(1)
    if pages > 1:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_fetch_page, p): p for p in range(2, pages + 1)}
            for fut in as_completed(futs):
                _, data = fut.result()
                rows.extend(data)

    df = pd.DataFrame(rows)
    df = df.rename(columns={
        "SECURITY_CODE": "代码",
        "SECURITY_NAME_ABBR": "名称",
        "EM2016": "em_full",
        "INDUSTRYCSRC1": "csrc_full",
        "PROVINCE": "地域",
    })
    df["代码"] = df["代码"].astype(str).str.zfill(6)
    for c in ("名称", "em_full", "csrc_full", "地域"):
        df[c] = df[c].fillna("").astype(str).str.strip().replace({"None": "", "nan": "", "-": ""})

    # 拆出东财一级/二级行业，二级行业（约 85-100 个）粒度最适合 A 股板块共振；缺失时退回证监会大类
    parts = df["em_full"].str.split("-", expand=True)
    df["行业1"] = parts[0].fillna("") if 0 in parts else ""
    df["行业2"] = parts[1].fillna("") if 1 in parts else ""
    df["行业3"] = parts[2].fillna("") if 2 in parts else ""
    csrc_p = df["csrc_full"].str.split("-", expand=True)
    csrc_l2 = csrc_p[1].fillna("") if 1 in csrc_p else ""
    df["行业"] = df["行业2"].where(df["行业2"].str.len() > 0, df["行业1"])
    df["行业"] = df["行业"].where(df["行业"].str.len() > 0, csrc_l2)

    df = df.drop_duplicates("代码").sort_values("代码").reset_index(drop=True)
    return df[["代码", "名称", "行业", "行业1", "行业2", "行业3", "csrc_full", "地域"]]


def main() -> None:
    t0 = time.time()
    print("=== Step 1c: 拉取全 A 股官方行业映射 (RPT_F10_BASIC_ORGINFO) ===", flush=True)
    df = fetch_all_a_industries()
    df.to_parquet(OUT_FP, index=False)

    daily_codes = {p.stem for p in (ROOT / "data/raw/daily").glob("*.parquet")}
    mapped = set(df.loc[df["行业"].str.len() > 0, "代码"])
    cov = len(daily_codes & mapped) / max(len(daily_codes), 1) * 100.0
    print(f"写入 {OUT_FP.name}: 共 {len(df):,} 只 A 股 | 二级行业 {df['行业'].nunique()} 个 | "
          f"一级行业 {df['行业1'].nunique()} 个 | 本地主板覆盖率 {cov:.2f}% ({len(daily_codes & mapped)}/{len(daily_codes)}) "
          f"| 耗时 {time.time() - t0:.1f}s", flush=True)
    print("\n样本预览：")
    print(df.head(8)[["代码", "名称", "行业", "行业1", "地域"]].to_string(index=False))


if __name__ == "__main__":
    main()
