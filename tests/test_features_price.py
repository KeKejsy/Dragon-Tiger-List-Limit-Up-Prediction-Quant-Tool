"""量价特征测试。板型、连板、量比口径，以及截断法防未来函数。"""
import unittest

import numpy as np
import pandas as pd

from src.features.price import (
    BOARD_NONE, BOARD_T, BOARD_TURNOVER, BOARD_YIZI, PRICE_FEATURES,
    build_price_features,
)


def _daily(rows):
    """rows: (open, high, low, close, preclose, volume)"""
    dates = pd.bdate_range("2024-01-02", periods=len(rows))
    return pd.DataFrame([{
        "date": d, "open": r[0], "high": r[1], "low": r[2],
        "close": r[3], "preclose": r[4], "volume": r[5],
    } for d, r in zip(dates, rows)])


def flat(n, price=10.0, vol=100):
    return [(price, price * 1.01, price * 0.99, price, price, vol)] * n


class TestBoardType(unittest.TestCase):
    def setUp(self):
        rows = flat(6) + [
            (11.00, 11.00, 11.00, 11.00, 10.00, 300),   # 一字板
            (11.50, 12.10, 11.40, 12.10, 11.00, 200),   # 换手板
            (13.31, 13.31, 12.00, 13.31, 12.10, 150),   # T 字板：开盘即涨停，盘中砸开后回封
        ]
        self.f = build_price_features(_daily(rows), "600001")

    def test_yizi(self):
        self.assertEqual(self.f.iloc[6]["p_board_type"], BOARD_YIZI)

    def test_turnover_board(self):
        self.assertEqual(self.f.iloc[7]["p_board_type"], BOARD_TURNOVER)

    def test_t_board(self):
        self.assertEqual(self.f.iloc[8]["p_board_type"], BOARD_T)

    def test_normal_day(self):
        self.assertEqual(self.f.iloc[0]["p_board_type"], BOARD_NONE)


class TestStreakAndLimit(unittest.TestCase):
    def setUp(self):
        rows = flat(6) + [
            (11.00, 11.00, 11.00, 11.00, 10.00, 300),   # 涨停 1
            (11.50, 12.10, 11.40, 12.10, 11.00, 200),   # 涨停 2
            (12.50, 13.31, 12.40, 13.00, 12.10, 150),   # 触板未封
            (13.00, 13.10, 12.50, 12.60, 13.00, 120),   # 普通
        ]
        self.f = build_price_features(_daily(rows), "600001")

    def test_streak(self):
        self.assertEqual(self.f.iloc[6]["p_zt_streak"], 1)
        self.assertEqual(self.f.iloc[7]["p_zt_streak"], 2)
        self.assertEqual(self.f.iloc[8]["p_zt_streak"], 0)

    def test_broke_limit_proxy(self):
        # 最高价 13.31 == 涨停价，收盘 13.00 < 涨停价 → 炸板
        self.assertEqual(self.f.iloc[8]["p_broke_limit"], 1)
        self.assertEqual(self.f.iloc[7]["p_broke_limit"], 0)

    def test_dist_to_limit_negative_when_not_sealed(self):
        self.assertLess(self.f.iloc[8]["p_dist_to_limit"], 0)
        self.assertAlmostEqual(self.f.iloc[7]["p_dist_to_limit"], 0.0, places=6)


class TestVolumeAndReturn(unittest.TestCase):
    def setUp(self):
        rows = flat(6) + [(11.00, 11.00, 11.00, 11.00, 10.00, 300)]
        self.f = build_price_features(_daily(rows), "600001")

    def test_vol_ratio_uses_prior_days(self):
        # 前 6 日均量 100，当日 300 → 3.0
        self.assertAlmostEqual(self.f.iloc[6]["p_vol_ratio"], 3.0, places=6)

    def test_ret_1(self):
        self.assertAlmostEqual(self.f.iloc[6]["p_ret_1"], 0.10, places=6)

    def test_new_high(self):
        # 收盘 11 高于前 20 日最高 10
        self.assertAlmostEqual(self.f.iloc[6]["p_new_high_20"], 0.10, places=6)


class TestSTLimitPrice(unittest.TestCase):
    def test_st_uses_5pct_before_2026_07(self):
        rows = flat(6) + [(10.50, 10.50, 10.50, 10.50, 10.00, 200)]
        f = build_price_features(_daily(rows), "600001", is_st=True)
        # ST 5%：涨停价 10.50，收盘 10.50 → 涨停
        self.assertEqual(f.iloc[6]["p_is_zt"], 1)

    def test_non_st_same_row_not_limit(self):
        rows = flat(6) + [(10.50, 10.50, 10.50, 10.50, 10.00, 200)]
        f = build_price_features(_daily(rows), "600001", is_st=False)
        # 普通股涨停价 11.00，收 10.50 不算涨停
        self.assertEqual(f.iloc[6]["p_is_zt"], 0)


class TestListedDays(unittest.TestCase):
    def test_old_stock_not_treated_as_new(self):
        """序列起点贴着数据起点 → 上市早于数据范围，不能标成次新。"""
        f = build_price_features(_daily(flat(30)), "600001", data_start="2024-01-02")
        self.assertEqual(f.iloc[0]["p_listed_days"], 9999.0)
        self.assertEqual(f["p_is_new_listed"].sum(), 0)
        self.assertEqual(f["p_is_subnew"].sum(), 0)

    def test_new_stock_flagged(self):
        """序列起点晚于数据起点 → 真的次新股，前 20 个交易日应标记。"""
        f = build_price_features(_daily(flat(30)), "600001", data_start="2023-01-02")
        self.assertEqual(f.iloc[0]["p_listed_days"], 0.0)
        self.assertEqual(int(f["p_is_new_listed"].sum()), 21)   # 第 1 到第 21 行（index 0-20）
        self.assertEqual(int(f["p_is_subnew"].sum()), 9)        # index 21-29


class TestNoLookahead(unittest.TestCase):
    def test_truncation_keeps_past_identical(self):
        rows = flat(6) + [
            (11.00, 11.00, 11.00, 11.00, 10.00, 300),
            (11.50, 12.10, 11.40, 12.10, 11.00, 200),
            (12.50, 13.31, 12.40, 13.00, 12.10, 150),
        ]
        df = _daily(rows)
        full = build_price_features(df, "600001")
        trunc = build_price_features(df.iloc[:-1], "600001")
        row_full = full.iloc[-2][PRICE_FEATURES]
        row_trunc = trunc.iloc[-1][PRICE_FEATURES]
        pd.testing.assert_series_equal(row_full, row_trunc, check_names=False)

    def test_truncation_identical_across_future_exdiv(self):
        """未来发生 10送10 除权时，因果复权不得改变历史任何一行的特征值，且除权当日不产生 -50% 假跳空。"""
        rows = flat(15, price=20.0) + [
            (20.20, 20.50, 19.80, 20.10, 20.00, 150),
            (10.05, 10.30, 9.95, 10.10, 20.10, 300),   # 未调整 preclose 的 10送10 除权日
        ]
        df = _daily(rows)
        full = build_price_features(df, "600001")
        trunc = build_price_features(df.iloc[:-1], "600001")
        pd.testing.assert_series_equal(
            full.iloc[-2][PRICE_FEATURES], trunc.iloc[-1][PRICE_FEATURES], check_names=False
        )
        self.assertAlmostEqual(full.iloc[-1]["p_gap_open"], 0.0, places=6)
        self.assertGreater(full.iloc[-1]["p_dist_to_limit"], -0.15)

    def test_rejects_non_main_board(self):
        with self.assertRaises(ValueError):
            build_price_features(_daily(flat(3)), "300001")


if __name__ == "__main__":
    unittest.main()
