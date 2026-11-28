"""封板特征测试。用构造的 48 根 bar 验证口径。"""
import unittest

import numpy as np
import pandas as pd

from src.features.seal import BARS_PER_DAY, SEAL_FEATURES, build_seal_features, rebuild_seal

LP = 11.00


def bars(closes, highs=None, opens=None, amounts=None):
    n = len(closes)
    highs = highs if highs is not None else closes
    opens = opens if opens is not None else closes
    amounts = amounts if amounts is not None else [1e6] * n
    return pd.DataFrame({
        "time": [f"{9 + (i * 5 + 35) // 60:02d}:{(i * 5 + 35) % 60:02d}" for i in range(n)],
        "open": opens, "high": highs, "low": closes, "close": closes, "amount": amounts,
    })


def flat(n, price=10.5):
    return [price] * n


class TestRebuildSeal(unittest.TestCase):
    def test_yizi_board(self):
        b = bars([LP] * BARS_PER_DAY, opens=[LP] * BARS_PER_DAY)
        r = rebuild_seal(b, LP)
        self.assertEqual(r["is_zt"], 1)
        self.assertEqual(r["is_auction_limit"], 1)
        self.assertEqual(r["first_idx"], 0)
        self.assertEqual(r["n_break"], 0)
        self.assertAlmostEqual(r["seal_ratio"], 1.0)

    def test_sealed_from_afternoon(self):
        b = bars(flat(24) + [LP] * 24)
        r = rebuild_seal(b, LP)
        self.assertEqual(r["is_zt"], 1)
        self.assertEqual(r["first_idx"], 24)     # 13:30 那根
        self.assertEqual(r["n_break"], 0)
        self.assertAlmostEqual(r["seal_ratio"], 0.5)
        self.assertEqual(r["seal_secs"], 24 * 300)

    def test_one_break_and_reseal(self):
        closes = flat(10) + [LP] * 10 + flat(5) + [LP] * 23
        r = rebuild_seal(bars(closes), LP)
        self.assertEqual(r["is_zt"], 1)
        self.assertEqual(r["n_break"], 1)
        self.assertEqual(r["first_idx"], 10)
        self.assertEqual(r["s_first_idx"] if "s_first_idx" in r else r["first_idx"], 10)

    def test_never_sealed_but_touched(self):
        closes = flat(48)
        highs = flat(30) + [LP] + flat(17)
        r = rebuild_seal(bars(closes, highs=highs), LP)
        self.assertEqual(r["is_zt"], 0)
        self.assertEqual(r["touched"], 1)
        self.assertIsNone(r["first_idx"])

    def test_tolerance_absorbs_rounding(self):
        """收盘比涨停价低 0.005 仍算封住——baostock 存在这种取整误差。"""
        b = bars([LP - 0.005] * 48)
        self.assertEqual(rebuild_seal(b, LP)["is_zt"], 1)
        b2 = bars([LP - 0.02] * 48)
        self.assertEqual(rebuild_seal(b2, LP)["is_zt"], 0)

    def test_post_seal_amount_ratio(self):
        amounts = [1e6] * 20 + [1e4] * 28     # 首封后几乎没量
        r = rebuild_seal(bars([10.5] * 20 + [LP] * 28, amounts=amounts), LP)
        self.assertLess(r["post_seal_amt_ratio"], 0.2)

    def test_first_minute(self):
        b = bars(flat(6) + [LP] * 42)
        r = rebuild_seal(b, LP)
        self.assertEqual(r["first_minute"], 35)   # 第 6 根 bar = 10:05，距 9:30 共 35 分钟

    def test_empty_and_bad_lp(self):
        self.assertEqual(rebuild_seal(pd.DataFrame(), LP)["is_zt"], 0)
        self.assertEqual(rebuild_seal(bars(flat(10)), np.nan)["is_zt"], 0)


class TestBuildSealFeatures(unittest.TestCase):
    def test_prefix_and_join_keys(self):
        minute = bars([10.5] * 24 + [LP] * 24)
        minute["date"] = "2024-06-03"
        minute["date"] = pd.to_datetime(minute["date"])   # 与真实数据一致：date 是日期
        daily = pd.DataFrame({
            "date": ["2024-06-03"], "preclose": [10.00],   # 涨停价 11.00
        })
        out = build_seal_features(minute, daily, "600001")
        self.assertEqual(len(out), 1)
        for c in SEAL_FEATURES:
            self.assertIn(c, out.columns)
        self.assertEqual(out.iloc[0]["s_is_zt"], 1)
        self.assertEqual(out.iloc[0]["code"], "600001")


if __name__ == "__main__":
    unittest.main()
