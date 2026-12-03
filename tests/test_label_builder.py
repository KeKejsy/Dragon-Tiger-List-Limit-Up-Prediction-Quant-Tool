"""标签模块单元测试。全部用构造数据，不依赖任何接口。"""
import unittest

import pandas as pd

from src.labels.builder import LabelConfig, build_labels, label_summary

COLS = ["date", "open", "high", "low", "close", "preclose"]


def make(rows):
    return pd.DataFrame(rows, columns=COLS)


class TestBasicLabels(unittest.TestCase):
    def test_normal_limit_up(self):
        """T+1 开盘 10.50、收盘 11.00，涨停价 11.00 → 涨停且可成交"""
        d = make([
            ("2024-06-03", 9.20, 9.30, 9.10, 9.20, 9.09),
            ("2024-06-04", 10.50, 11.00, 10.40, 11.00, 10.00),
        ])
        r = build_labels(d, "600000")
        row = r.iloc[0]
        self.assertAlmostEqual(row["lp_next"], 11.00, places=2)
        self.assertEqual(row["y_limit"], 1.0)
        self.assertEqual(row["y_limit_tradable"], 1.0)
        self.assertAlmostEqual(row["gap"], 5.00, places=2)
        self.assertAlmostEqual(row["intraday"], 4.76, places=2)

    def test_yizi_board_not_tradable(self):
        """一字板：开盘就在涨停价，y_limit=1 但 y_limit_tradable 无效"""
        d = make([
            ("2024-06-03", 9.20, 9.30, 9.10, 9.20, 9.09),
            ("2024-06-04", 11.00, 11.00, 11.00, 11.00, 10.00),
        ])
        r = build_labels(d, "600000").iloc[0]
        self.assertEqual(r["y_limit"], 1.0)
        self.assertTrue(pd.isna(r["y_limit_tradable"]), "一字板应判为不可成交")
        self.assertAlmostEqual(r["gap"], 10.00, places=2)
        self.assertAlmostEqual(r["intraday"], 0.0, places=2)

    def test_5pct_but_not_limit(self):
        """T+1 收盘 10.50，涨 5% 但没封板"""
        d = make([
            ("2024-06-03", 9.20, 9.30, 9.10, 9.20, 9.09),
            ("2024-06-04", 10.10, 10.60, 10.00, 10.50, 10.00),
        ])
        r = build_labels(d, "600000").iloc[0]
        self.assertEqual(r["y_limit"], 0.0)
        self.assertEqual(r["y_5pct"], 1.0)
        self.assertEqual(r["y_limit_tradable"], 0.0)

    def test_below_5pct(self):
        d = make([
            ("2024-06-03", 9.20, 9.30, 9.10, 9.20, 9.09),
            ("2024-06-04", 10.10, 10.50, 10.00, 10.40, 10.00),
        ])
        r = build_labels(d, "600000").iloc[0]
        self.assertEqual(r["y_5pct"], 0.0)
        self.assertEqual(r["y_limit"], 0.0)

    def test_limit_down(self):
        d = make([
            ("2024-06-03", 9.20, 9.30, 9.10, 9.20, 9.09),
            ("2024-06-04", 9.20, 9.30, 9.00, 9.00, 10.00),
        ])
        r = build_labels(d, "600000").iloc[0]
        self.assertEqual(r["y_limit"], 0.0)
        self.assertEqual(r["y_5pct"], 0.0)
        self.assertAlmostEqual(r["ret_t1"], -10.00, places=2)


class TestExRight(unittest.TestCase):
    def test_dividend_day_uses_preclose(self):
        """除权日：T 日收盘 20.00，T+1 前收 10.00（10送10），涨停价应按 10.00 算 = 11.00

        如果误用 T 日 close 20.00，会算成 22.00，整个标签错。
        """
        d = make([
            ("2024-06-03", 20.00, 20.10, 19.90, 20.00, 19.80),
            ("2024-06-04", 10.50, 11.00, 10.40, 11.00, 10.00),
        ])
        r = build_labels(d, "600000").iloc[0]
        self.assertAlmostEqual(r["lp_next"], 11.00, places=2, msg="必须用 T+1 的 preclose")
        self.assertEqual(r["y_limit"], 1.0)

    def test_unadjusted_preclose_on_ex_right_marked_invalid(self):
        """真实数据源 preclose 恒等于昨收（20.00），10送10 当天开收 ~10.50，假跳空 -47.5%，应判无效"""
        d = make([
            ("2024-06-03", 20.00, 20.10, 19.90, 20.00, 19.80),
            ("2024-06-04", 10.50, 11.00, 10.40, 11.00, 20.00),
        ])
        r = build_labels(d, "600000").iloc[0]
        self.assertEqual(r["valid"], 0)
        self.assertTrue(pd.isna(r["gap"]))
        self.assertTrue(pd.isna(r["y_limit"]))


class TestInvalidCases(unittest.TestCase):
    def test_suspension_long_gap(self):
        """停牌一个多月，标签应无效"""
        d = make([
            ("2024-06-03", 9.20, 9.30, 9.10, 9.20, 9.09),
            ("2024-07-15", 9.50, 10.10, 9.40, 10.10, 9.20),
        ])
        r = build_labels(d, "600000").iloc[0]
        self.assertEqual(r["valid"], 0)
        self.assertTrue(pd.isna(r["y_limit"]))

    def test_last_row_has_no_label(self):
        d = make([
            ("2024-06-03", 9.20, 9.30, 9.10, 9.20, 9.09),
            ("2024-06-04", 9.50, 9.60, 9.40, 9.50, 9.20),
        ])
        r = build_labels(d, "600000")
        self.assertEqual(r.iloc[0]["valid"], 1)
        self.assertEqual(r.iloc[1]["valid"], 0)

    def test_non_main_board_raises(self):
        d = make([
            ("2024-06-03", 9.20, 9.30, 9.10, 9.20, 9.09),
            ("2024-06-04", 9.50, 9.60, 9.40, 9.50, 9.20),
        ])
        with self.assertRaises(ValueError):
            build_labels(d, "300750")

    def test_missing_column_raises(self):
        d = pd.DataFrame({"date": ["2024-06-03"], "close": [9.2]})
        with self.assertRaises(ValueError):
            build_labels(d, "600000")


class TestSTBreakpoint(unittest.TestCase):
    def test_st_5pct_before_july_2026(self):
        """2026-07-03 主板 ST 涨停价 5%"""
        d = make([
            ("2026-07-02", 10.00, 10.00, 10.00, 10.00, 9.80),
            ("2026-07-03", 10.20, 10.50, 10.10, 10.50, 10.00),
        ])
        r = build_labels(d, "600000", is_st=True).iloc[0]
        self.assertAlmostEqual(r["lp_next"], 10.50, places=2)
        self.assertEqual(r["y_limit"], 1.0)

    def test_st_10pct_after_july_2026(self):
        """2026-07-06 起主板 ST 涨停价 10%"""
        d = make([
            ("2026-07-03", 10.00, 10.00, 10.00, 10.00, 9.80),
            ("2026-07-06", 10.50, 11.00, 10.40, 11.00, 10.00),
        ])
        r = build_labels(d, "600000", is_st=True).iloc[0]
        self.assertAlmostEqual(r["lp_next"], 11.00, places=2)
        self.assertEqual(r["y_limit"], 1.0)


class TestSummary(unittest.TestCase):
    def test_summary_runs(self):
        d = make([
            ("2024-06-03", 9.20, 9.30, 9.10, 9.20, 9.09),
            ("2024-06-04", 10.50, 11.00, 10.40, 11.00, 10.00),
            ("2024-06-05", 11.00, 11.50, 10.80, 11.20, 11.00),
        ])
        s = label_summary(build_labels(d, "600000"))
        self.assertEqual(s["样本数"], 2)
        self.assertIn("收盘涨停", s)


class TestConfig(unittest.TestCase):
    def test_custom_threshold(self):
        cfg = LabelConfig(limit_pct=0.03)
        d = make([
            ("2024-06-03", 9.20, 9.30, 9.10, 9.20, 9.09),
            ("2024-06-04", 10.10, 10.60, 10.00, 10.40, 10.00),
        ])
        r = build_labels(d, "600000", cfg=cfg).iloc[0]
        self.assertEqual(r["y_5pct"], 1.0)  # 涨 4% 也满足 3% 阈值


if __name__ == "__main__":
    unittest.main(verbosity=2)
