"""龙虎榜增量合并（21_update_latest.merge_lhb）的正确性。

P0-3 的病灶：`drop_duplicates(keep="first")` 让 old（当天拉的时候「上榜后N日」
还是 NaN）永远盖住 new（第二天重拉回来、已经被东财补上了值）。
症状是 11-27 之后每天新增的那一天，「上榜后1日」永久 0% 有值。

但直接改成 keep="last" 是另一个坑：new 里「上榜后10日」还没发生（NaN），
会反过来盖掉 old 已有的值。两边各有更全的列，只能逐列取非空。
"""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

upd = importlib.import_module("21_update_latest")   # 文件名以数字开头

AFTER = ["上榜后1日", "上榜后2日", "上榜后5日", "上榜后10日"]


def row(code="000001", day="2026-11-27", reason="日涨幅偏离值达7%", 序号=1, **kw):
    rec = {"序号": 序号, "代码": code, "名称": "测试股",
           "上榜日": pd.Timestamp(day), "收盘价": 10.0, "上榜原因": reason,
           **{c: np.nan for c in AFTER}}
    rec.update(kw)
    return rec


def frame(rows):
    df = pd.DataFrame(rows)
    df["上榜日"] = pd.to_datetime(df["上榜日"])
    return df


def empty_frame():
    """列齐但零行的 new —— 接口返回空的情况。"""
    return frame([row()]).iloc[0:0]


class TestMergeFillsFromNew(unittest.TestCase):
    def test_new_value_fills_old_nan(self):
        # 当天拉的 old 里「上榜后1日」是 NaN，第二天拉回的值必须写进去
        old = frame([row()])
        new = frame([row(上榜后1日=0.052)])
        out = upd.merge_lhb(old, new)
        self.assertEqual(len(out), 1, "同 key 应该是一行，不该变成两行")
        self.assertAlmostEqual(float(out.loc[0, "上榜后1日"]), 0.052)

    def test_all_four_after_columns_fill(self):
        old = frame([row()])
        new = frame([row(**{c: 0.01 * i for i, c in enumerate(AFTER, start=1)})])
        out = upd.merge_lhb(old, new)
        for i, c in enumerate(AFTER, start=1):
            self.assertAlmostEqual(float(out.loc[0, c]), 0.01 * i, msg=c)

    def test_new_other_fields_win(self):
        # 同一行被重拉，收盘价这类当天就有的字段以新值为准（可能有除权修正）
        old = frame([row(收盘价=10.0)])
        new = frame([row(收盘价=9.8)])
        out = upd.merge_lhb(old, new)
        self.assertAlmostEqual(float(out.loc[0, "收盘价"]), 9.8)


class TestMergeKeepsOldWhereNewIsNa(unittest.TestCase):
    def test_new_nan_does_not_clobber_old_value(self):
        # 11-27 那天重拉时「上榜后10日」还没发生，不能把老的 0.3 抹掉
        old = frame([row(上榜后1日=0.05, 上榜后10日=0.30)])
        new = frame([row(上榜后1日=0.05)])
        out = upd.merge_lhb(old, new)
        self.assertAlmostEqual(float(out.loc[0, "上榜后10日"]), 0.30)

    def test_both_directions_simultaneously(self):
        # 真实场景：new 补上了「1日」，old 还留着「10日」
        old = frame([row(上榜后10日=0.30)])
        new = frame([row(上榜后1日=0.05)])
        out = upd.merge_lhb(old, new)
        self.assertAlmostEqual(float(out.loc[0, "上榜后1日"]), 0.05)
        self.assertAlmostEqual(float(out.loc[0, "上榜后10日"]), 0.30)


class TestMergeKeepsOldId(unittest.TestCase):
    def test_row_number_stays_old(self):
        # 序号 是东财每次拉取时从 1 重编的行号，没有语义。
        # 让它跟着 new 走，同一行只是被重拉一次编号就变了（实测 215 行）。
        old = frame([row(序号=7)])
        new = frame([row(序号=99, 上榜后1日=0.01)])
        out = upd.merge_lhb(old, new)
        self.assertEqual(int(out.loc[0, "序号"]), 7)

    def test_new_row_keeps_its_own_number(self):
        old = frame([row(day="2026-11-26", 序号=1)])
        new = frame([row(day="2026-11-27", 序号=2)])
        out = upd.merge_lhb(old, new)
        self.assertEqual(sorted(out["序号"].tolist()), [1, 2])


class TestMergeKeepsRowOrder(unittest.TestCase):
    """行序不是洁癖：`_collapse_duplicates` 按行序留下同股同日的第一条。"""

    def test_order_follows_old(self):
        old = frame([row(code="000005"), row(code="000001"), row(code="000003")])
        new = frame([row(code="000001", 上榜后1日=0.01)])
        out = upd.merge_lhb(old, new)
        self.assertEqual(out["代码"].tolist(), ["000005", "000001", "000003"])

    def test_new_rows_appended_after_old(self):
        # 与 concat([old, new]) 的顺序一致：新行只在同一天内排到后面
        old = frame([row(code="000003"), row(code="000001")])
        new = frame([row(code="000002")])
        out = upd.merge_lhb(old, new)
        self.assertEqual(out["代码"].tolist(), ["000003", "000001", "000002"])

    def test_duplicate_collapse_picks_the_same_row_as_before(self):
        # 同股同日两个上榜原因，资金字段不同（真实数据里确实有）：
        # 合并后必须还是留下 old 里排在前面的那条，否则净买额会漂移
        old = frame([row(reason="日涨幅偏离值达7%", 龙虎榜净买额=1.0),
                     row(reason="换手率达20%", 龙虎榜净买额=9.0)])
        new = frame([row(reason="日涨幅偏离值达7%", 上榜后1日=0.01),
                     row(reason="换手率达20%", 上榜后1日=0.01)])
        out = upd.merge_lhb(old, new)
        first = out.iloc[0]
        self.assertEqual(first["上榜原因"], "日涨幅偏离值达7%")
        self.assertAlmostEqual(float(first["龙虎榜净买额"]), 1.0)


class TestMergeRowSet(unittest.TestCase):
    def test_old_only_row_survives(self):
        # 历史行不能因为这次没拉到就被删
        old = frame([row(code="000001", day="2026-11-20"),
                     row(code="000002", day="2026-11-20", 序号=2)])
        new = frame([row(code="000002", day="2026-11-20", 序号=2, 上榜后1日=0.01)])
        out = upd.merge_lhb(old, new)
        self.assertEqual(len(out), 2)
        self.assertEqual(set(out["代码"]), {"000001", "000002"})

    def test_new_only_row_is_appended(self):
        old = frame([row(day="2026-11-26")])
        new = frame([row(day="2026-11-27", 序号=2)])
        out = upd.merge_lhb(old, new)
        self.assertEqual(len(out), 2)
        self.assertEqual(out["上榜日"].max(), pd.Timestamp("2026-11-27"))

    def test_same_code_different_reason_is_two_rows(self):
        # 「上榜原因」在 key 里：同一天同一只票因两个原因上榜，是两行
        old = frame([row(reason="日涨幅偏离值达7%")])
        new = frame([row(reason="连续三个交易日涨幅达20%")])
        out = upd.merge_lhb(old, new)
        self.assertEqual(len(out), 2)

    def test_duplicate_keys_do_not_crash(self):
        # combine_first 索引必须唯一，重复键会被 drop_duplicates 先处理掉
        old = frame([row(), row(序号=9)])
        new = frame([row(上榜后1日=0.02)])
        out = upd.merge_lhb(old, new)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(float(out.loc[0, "上榜后1日"]), 0.02)

    def test_no_cartesian_blowup(self):
        old = frame([row(code=f"{i:06d}", 序号=i) for i in range(30)])
        new = frame([row(code=f"{i:06d}", 序号=i) for i in range(30)])
        self.assertEqual(len(upd.merge_lhb(old, new)), 30)


class TestMergeShape(unittest.TestCase):
    def test_sorted_by_date(self):
        old = frame([row(day="2026-11-26"), row(code="000002", day="2026-11-30", 序号=2)])
        new = frame([row(code="000003", day="2026-11-27", 序号=3)])
        out = upd.merge_lhb(old, new)
        self.assertTrue(out["上榜日"].is_monotonic_increasing)
        self.assertEqual(list(out["上榜日"]),
                         [pd.Timestamp("2026-11-26"), pd.Timestamp("2026-11-27"),
                          pd.Timestamp("2026-11-30")])

    def test_column_order_keeps_old_layout(self):
        # parquet 列顺序天天变会让 diff 噪声很大
        old = frame([row()])
        new = frame([row(上榜后1日=0.01)])
        new = new[["代码", "上榜日", "上榜原因", "上榜后1日", "序号", "名称", "收盘价"]]
        out = upd.merge_lhb(old, new)
        self.assertEqual(list(out.columns), list(old.columns))

    def test_int_column_stays_int(self):
        # 序号 本来 int64，掺进 NaN 会静默变 float
        old = frame([row(序号=1)])
        new = frame([row(序号=1, 上榜后1日=0.01)])
        out = upd.merge_lhb(old, new)
        self.assertEqual(str(out["序号"].dtype), "int64")

    def test_empty_new_returns_old_untouched(self):
        old = frame([row(), row(code="000002", day="2026-11-26", 序号=2)])
        out = upd.merge_lhb(old, empty_frame())
        pd.testing.assert_frame_equal(out, old)


if __name__ == "__main__":
    unittest.main()
