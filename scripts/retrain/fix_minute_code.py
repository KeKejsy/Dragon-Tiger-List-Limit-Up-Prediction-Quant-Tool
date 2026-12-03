"""修 minute 文件的 code 列：只填标识，不动任何 OHLCV。

来源：21_update_latest.step_minute 追加行时没回填 code（002771 从 11-19 起、
000544 从 11-25 起），26 回补的第一批也是旧版写入。下游 build_seal_features
用外部传入的 code，不读这一列，所以不影响特征 —— 但文件格式不一致，
以后按 code 过滤会静默丢行。

规则：
    - 有 code 列但部分 NaN → 只填 NaN，已有值不动
    - 没有 code 列 → 新增该列
    - 一行 OHLCV 都不碰

校验：每个文件改前/改后行数、交易日数、OHLCV 的 md5 必须完全一致。
"""
import glob
import hashlib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

MINUTE = Path("data/raw/minute")
COLS = ["date", "time", "open", "high", "low", "close", "volume", "amount", "code"]


def digest(df: pd.DataFrame) -> str:
    h = hashlib.md5()
    for c in ("date", "time", "open", "high", "low", "close", "volume", "amount"):
        h.update(pd.util.hash_pandas_object(df[c], index=False).values.tobytes())
    return h.hexdigest()


def main() -> None:
    files = sorted(MINUTE.glob("*.parquet"))
    fixed = skipped = 0
    rows_filled = 0
    problems = []

    for i, fp in enumerate(files, 1):
        names = pq.ParquetFile(fp).schema.names
        code = fp.stem                      # sh.600004
        need_col = "code" not in names

        d = pd.read_parquet(fp)
        n_before, days_before, dig_before = len(d), d["date"].nunique(), digest(d)

        if need_col:
            d["code"] = code
        else:
            n_nan = int(d["code"].isna().sum())
            if not n_nan:
                skipped += 1
                continue
            d.loc[d["code"].isna(), "code"] = code
            rows_filled += n_nan

        d = d[COLS]
        d.to_parquet(fp, index=False)

        chk = pd.read_parquet(fp)
        if (len(chk) != n_before or chk["date"].nunique() != days_before
                or digest(chk) != dig_before
                or int(chk["code"].isna().sum()) != 0):
            problems.append(fp.stem)
        else:
            fixed += 1

        if i % 500 == 0:
            print(f"  ... {i}/{len(files)}")

    print(f"\n修复 {fixed} 个文件 | 无需处理 {skipped} | 填了 {rows_filled:,} 行")
    print(f"校验不通过：{len(problems)} 个 {problems[:5]}")


if __name__ == "__main__":
    main()
