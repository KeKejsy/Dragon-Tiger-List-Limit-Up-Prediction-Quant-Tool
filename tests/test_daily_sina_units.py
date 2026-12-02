"""04b 新浪日线的单位换算。

新浪 `volume` 是**股**，东财是**手**，差 100 倍。混源文件里
「当日(股) / 前5日均量(手)」会让量比虚高 100 倍 —— 2026-11-28 那次
「未封板跌 10% 的票被算成 78% 涨停概率」就是这个引起的。

当时的修法只改了 21（增量路径），04b（从零重建路径）留了雷：注释写着
「volume 单位是股」，实现里没有换算。这组用例盯的就是那行。
"""

import importlib
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

sina = importlib.import_module("04b_fetch_daily_sina")   # 文件名以数字开头


def raw_frame(n: int = 90, volume: int = 1_000_000) -> pd.DataFrame:
    """仿新浪接口返回：日期连续、最后一列单位是股。"""
    days = pd.bdate_range("2026-06-01", periods=n)
    return pd.DataFrame({
        "date": days.strftime("%Y-%m-%d"),
        "open": 10.0, "high": 10.5, "low": 9.8,
        "close": [10.0 + 0.01 * i for i in range(n)],
        "volume": volume,
        "amount": 1_000_000.0,
        "outstanding_share": 5e8,
        "turnover": 0.02,
    })


class TestVolumeUnit(unittest.TestCase):
    def test_volume_divided_by_100(self):
        out = sina.normalize(raw_frame(volume=1_000_000), "000001")
        self.assertIsNotNone(out)
        self.assertAlmostEqual(float(out["volume"].iloc[0]), 10_000.0)

    def test_not_left_in_shares(self):
        # 原来这个数会原样留下来（1e6 股），量比因此虚高 100 倍
        out = sina.normalize(raw_frame(volume=1_000_000), "000001")
        self.assertLess(float(out["volume"].max()), 100_000)

    def test_volume_scale_matches_dongcai(self):
        # 4,000 万股 = 40 万手，落在 A 股主板日成交量的正常量级
        out = sina.normalize(raw_frame(volume=40_000_000), "000001")
        self.assertAlmostEqual(float(out["volume"].iloc[0]), 400_000.0)


class TestSchema(unittest.TestCase):
    def test_columns_match_step4(self):
        out = sina.normalize(raw_frame(), "600000")
        self.assertEqual(list(out.columns),
                         ["code", "date", "open", "high", "low", "close", "preclose",
                          "volume", "amount", "amplitude", "pct_chg", "chg", "turn",
                          "float_cap", "src"])

    def test_first_row_dropped_for_preclose(self):
        # preclose 用 shift(1) 构造，第一行必然缺，要丢掉
        out = sina.normalize(raw_frame(90), "000001")
        self.assertEqual(len(out), 89)
        self.assertTrue(out["preclose"].notna().all())

    def test_src_marked_sina(self):
        out = sina.normalize(raw_frame(), "000001")
        self.assertTrue((out["src"] == "sina").all())

    def test_too_short_returns_none(self):
        self.assertIsNone(sina.normalize(raw_frame(30), "000001"))

    def test_empty_returns_none(self):
        self.assertIsNone(sina.normalize(pd.DataFrame(), "000001"))


if __name__ == "__main__":
    unittest.main()
