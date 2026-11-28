"""涨停价模块单元测试。

用例里带 ★ 的是实盘验证过的真实数据（2026-11-26 东财涨停池核对）。
"""
import unittest
from datetime import date

from src.config.regime import classify_board, limit_ratio
from src.labels.limit_price import (
    TOL,
    floor_price,
    is_limit_down,
    is_limit_up,
    limit_price,
)


class TestBoardClassify(unittest.TestCase):
    def test_main_board(self):
        for code in ("600000", "601398", "603703", "605058", "000001", "001979", "002713"):
            self.assertTrue(classify_board(code).endswith("main"), code)

    def test_non_main(self):
        self.assertEqual(classify_board("300750"), "chinext")
        self.assertEqual(classify_board("688981"), "star")
        self.assertEqual(classify_board("830799"), "bse")


class TestLimitPrice(unittest.TestCase):
    def test_plain_10pct(self):
        # 10 元 → 11.00
        self.assertAlmostEqual(
            limit_price(10.00, "600000", False, date(2024, 6, 3)), 11.00, places=2
        )
        self.assertAlmostEqual(
            floor_price(10.00, "600000", False, date(2024, 6, 3)), 9.00, places=2
        )

    def test_round_half_up_boundary(self):
        """前收 3.05 * 1.1 = 3.355，正确 3.36；Python 内置 round 给 3.35。

        全量扫描前收 1.00~100.00 共 9900 个价格，round 有 130 个算错（1.3%）。
        1.6 万条样本里就是 200+ 条标签错，必须用 Decimal。
        """
        self.assertAlmostEqual(
            limit_price(3.05, "600000", False, date(2024, 6, 3)), 3.36, places=2
        )
        self.assertEqual(round(3.05 * 1.1, 2), 3.35)  # 反证：内置 round 是错的

    def test_round_half_up_more_cases(self):
        """另外几个 round 会翻车的前收价"""
        cases = [(1.15, 1.27), (1.45, 1.60), (4.55, 5.01), (7.55, 8.31)]
        for pre, expected in cases:
            got = limit_price(pre, "600000", False, date(2024, 6, 3))
            self.assertAlmostEqual(got, expected, places=2, msg=f"前收 {pre}")

    def test_real_case_600814(self):
        """★ 杭州解百 2026-11-26：前收 8.35，涨停 9.19，东财最新价 9.19"""
        lp = limit_price(8.35, "600814", False, date(2026, 11, 26))
        self.assertAlmostEqual(lp, 9.19, places=2)
        self.assertTrue(is_limit_up(9.19, lp))

    def test_real_case_002713(self):
        """★ 东易日盛 2026-11-26：前收 6.91，涨停 7.60"""
        lp = limit_price(6.91, "002713", False, date(2026, 11, 26))
        self.assertAlmostEqual(lp, 7.60, places=2)

    def test_st_breakpoint_before(self):
        """2026-07-05 主板 ST 仍然是 5%"""
        lp = limit_price(10.00, "600000", True, date(2026, 7, 5))
        self.assertAlmostEqual(lp, 10.50, places=2)

    def test_st_breakpoint_after(self):
        """2026-07-06 起主板 ST 改为 10%"""
        lp = limit_price(10.00, "600000", True, date(2026, 7, 6))
        self.assertAlmostEqual(lp, 11.00, places=2)

    def test_chinext_breakpoint(self):
        """创业板 2020-08-24 前 10%，之后 20%"""
        self.assertAlmostEqual(
            limit_price(10.00, "300750", False, date(2020, 8, 21)), 11.00, places=2
        )
        self.assertAlmostEqual(
            limit_price(10.00, "300750", False, date(2020, 8, 24)), 12.00, places=2
        )

    def test_star_20pct(self):
        self.assertAlmostEqual(
            limit_price(10.00, "688981", False, date(2024, 6, 3)), 12.00, places=2
        )

    def test_st_on_chinext_stays_20pct(self):
        """创业板 ST 也是 20%，不受主板 ST 规则影响"""
        self.assertAlmostEqual(
            limit_price(10.00, "300001", True, date(2026, 11, 26)), 12.00, places=2
        )


class TestTolerance(unittest.TestCase):
    def test_float_noise_not_break_detection(self):
        """9.185 这种浮点噪声必须被判为涨停"""
        lp = 9.19
        self.assertTrue(is_limit_up(9.185, lp))
        self.assertTrue(is_limit_up(9.19, lp))
        self.assertFalse(is_limit_up(9.18, lp))  # 差 1 分，确实没封住

    def test_limit_down_tolerance(self):
        fp = 9.00
        self.assertTrue(is_limit_down(9.005, fp))
        self.assertFalse(is_limit_down(9.02, fp))

    def test_tol_value(self):
        self.assertEqual(TOL, 0.005)


if __name__ == "__main__":
    unittest.main(verbosity=2)
